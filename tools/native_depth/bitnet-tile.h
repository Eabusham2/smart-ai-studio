// Decode Microsoft's packed TL weights in place. Coordinates and axis order
// follow utils/convert-hf-to-gguf-bitnet.py at the pinned BitNet revision.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

struct studio_tl_layout {
    int m, k, bm, bk, bmm;  // publisher names BM, BK, bmm in kernel_config.ini
};

static inline int studio_tl_layout_for(int m, int k, struct studio_tl_layout * tile) {
    const char * cursor = getenv("SMARTAI_BITNET_TILE_LAYOUT");
    while (cursor && *cursor) {
        if (sscanf(cursor, "%d,%d,%d,%d,%d", &tile->m, &tile->k, &tile->bm,
                   &tile->bk, &tile->bmm) != 5) return 0;
        if (tile->m == m && tile->k == k) return 1;
        cursor = strchr(cursor, ';');
        if (cursor) ++cursor;
    }
    return 0;
}

static inline int studio_tl_pair(uint8_t byte, int column) {
    unsigned code = (column % 4 < 2) ? byte >> 4 : byte & 15;
    return (int)(column % 2 == 0 ? code / 3 : code % 3) - 1;
}

static inline int studio_tl_value(const uint8_t * packed, int type, const struct studio_tl_layout * t,
                                  int row, int col) {
    const int rm = row % t->bm, inner = rm % t->bmm, ck = col % t->bk;
    if (type == 38) {
        const int by = 256 / t->bmm;
        size_t group = (size_t)(row / t->bm) * (t->k / t->bk) + col / t->bk;
        group = group * (t->bm / t->bmm) + rm / t->bmm;
        group = group * (t->bk / by) + ck / by;
        group = group * (t->bmm / 16) + inner / 16;
        group = group * (by / 4) + (ck % by) / 4;
        return studio_tl_pair(packed[group * 16 + inner % 16], ck);
    }

    const int prefix = t->k - t->k % t->bk;
    const size_t magnitudes = (size_t)t->m * prefix / 6;
    const size_t signs = (size_t)t->m * prefix / 24;
    // The publisher permutes eight-row groups 0,2,1,3 before writing.
    const int lane = (inner & 7) | ((inner & 8) << 1) | ((inner & 16) >> 1);
    if (col >= prefix) {
        const int tail = col - prefix;
        size_t tile = (size_t)(row / t->bm) * ((t->k - prefix) / 32) + tail / 32;
        tile = tile * (t->bm / 32) + rm / 32;
        tile = tile * 8 + (tail % 32) / 4;
        return studio_tl_pair(packed[magnitudes + signs + tile * 32 + lane], tail);
    }

    size_t tile = (size_t)(row / t->bm) * (prefix / t->bk) + col / t->bk;
    tile = tile * (t->bm / 32) + rm / 32;
    uint8_t pair = packed[(tile * (t->bk / 6) + ck / 6) * 32 + lane];
    int ternary = ck % 6 < 3 ? pair >> 4 : pair & 15;
    const size_t sign_index = magnitudes + (tile * (t->bk / 24) + ck / 24) * 32 + (inner % 16) * 2;
    const unsigned sign_word = packed[sign_index] | ((unsigned)packed[sign_index + 1] << 8);
    const unsigned bit = 15 - (ck % 24) / 3 * 2 - inner / 16;
    if ((sign_word >> bit) & 1) ternary = -ternary;
    const unsigned code = (unsigned)(ternary + 13);
    return (int)((ck % 3 == 0) ? code / 9 : (ck % 3 == 1) ? (code / 3) % 3 : code % 3) - 1;
}

#ifndef STUDIO_TL_DECODER_ONLY
static inline void studio_tl_matmul(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0], * x = dst->src[1];
    struct studio_tl_layout tile;
    GGML_ASSERT(w->ne[2] == 1 && w->ne[3] == 1 && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(x->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(studio_tl_layout_for((int)w->ne[1], (int)w->ne[0], &tile));
    GGML_ASSERT(tile.bm > 0 && tile.bk > 0 && tile.bmm > 0 && tile.m % tile.bm == 0 && tile.bm % tile.bmm == 0);
    if (w->type == GGML_TYPE_TL1) {
        GGML_ASSERT((tile.bmm == 32 || tile.bmm == 64) && tile.k % tile.bk == 0 && tile.bk % (256 / tile.bmm) == 0);
    } else {
        GGML_ASSERT(tile.bmm == 32 && tile.k >= 256 && tile.bk % 24 == 0 && (tile.k % tile.bk) % 32 == 0);
    }
    const uint8_t * packed = (const uint8_t *)w->data;
    float scale;
    memcpy(&scale, packed + ggml_nbytes(w) - 32, sizeof(scale));
    // Decode one bounded row tile per thread. Never expand a resident matrix
    // or duplicate its bytes for a recurrent pass. Prefill may contain many columns.
    for (int row = params->ith; row < tile.m; row += params->nth) {
        for (int start = 0; start < tile.k; start += 256) {
            int8_t weights[256];
            const int length = tile.k - start < 256 ? tile.k - start : 256;
            for (int j = 0; j < length; ++j)
                weights[j] = (int8_t)studio_tl_value(packed, (int)w->type, &tile, row, start+j);
            for (int64_t batch = 0; batch < x->ne[3]; ++batch)
                for (int64_t plane = 0; plane < x->ne[2]; ++plane)
                    for (int64_t n = 0; n < x->ne[1]; ++n) {
                        const float * column = (const float *)((const char *)x->data + batch*x->nb[3] + plane*x->nb[2] + n*x->nb[1]);
                        float * out = (float *)((char *)dst->data + batch*dst->nb[3] + plane*dst->nb[2] + n*dst->nb[1]) + row;
                        float sum = 0.f;
                        for (int j = 0; j < length; ++j) sum += (float)weights[j] * column[start+j];
                        *out = (start == 0 ? 0.f : *out) + sum * scale;
                    }
        }
    }
}
#endif
