"""Patch the publisher's Qwen4Exp graph used by the Strata Gyro and Q2_0 GGUFs."""


def patch_ple_reader(source: str) -> str:
    """Use Darwin's descriptor-level file cache control for on-demand PLE reads."""
    old = "    return open(fname.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));"
    if source.count(old) != 1:
        raise ValueError("Unexpected POSIX PLE reader in the pinned publisher fork")
    return source.replace(old, """#if defined(__APPLE__)
    const int fd = open(fname.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd != ple_fd_invalid && direct && fcntl(fd, F_NOCACHE, 1) == -1) {
        // Preserve the error for the caller's existing logged buffered retry.
        const int saved_errno = errno;
        close(fd);
        errno = saved_errno;
        return ple_fd_invalid;
    }
    return fd;
#else
""" + old + """
#endif""")


def patch_graph(source: str) -> str:
    # Hyper-connections carry several residual streams. The post-attention
    # tensor `cur` has already mixed them and cannot be the recurrence anchor.
    # Keep the full [embedding, HC streams, tokens] residual through each pass.
    # The caller aliases physical layer tensors and copies is_recr_impl,
    # is_ple_impl and dsv4_compress_ratios to each logical layer before the
    # hybrid memory allocator assigns the GDN, attention and QSA index caches.
    start = """    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = res_hc;"""
    end = '        cb(res_hc, "l_last", il);'
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("Unexpected Qwen4Exp residual graph in the pinned publisher fork")
    return source.replace(start, "    studio_depth::graph depth(n_layer);\n" + start +
                          "\n        depth.enter(il, res_hc);").replace(
        end, "        res_hc = depth.leave(ctx0, il, res_hc);\n" + end)
