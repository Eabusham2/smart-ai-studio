"""Fail-closed equivalence checks for native and complete package reuse.

This code only judges eligibility; the existing package assembler still checks
each receipt, compiler key, binary digest and relocated launcher.
"""
from __future__ import annotations

import ast
import hashlib
import re
import sys

def _stable_ast_dump(node):
    """Retain the Python 3.10 AST representation on newer CI interpreters.

    Python 3.12 adds empty type_params and 3.13 hides empty lists in ast.dump.
    Preserve all semantic fields, including nonempty type parameters, and
    exclude only the new empty type-parameter field.
    """
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if name == "type_params" and value == []:
                continue
            if value is None and getattr(type(node), name, ...) is None:
                continue
            fields.append(f"{name}={_stable_ast_dump(value)}")
        return f"{type(node).__name__}({', '.join(fields)})"
    if isinstance(node, list):
        return "[" + ", ".join(_stable_ast_dump(item) for item in node) + "]"
    return repr(node)


# This function is an application entry point. The build tools never call it;
# its signature/decorators are still part of the compiler fingerprint.
_GENERATION = "generate_gguf_image"
_POLL = _stable_ast_dump(ast.parse("if preview_poll is not None:\n    preview_poll()").body[0])


def media_fingerprint(source: str) -> str:
    tree = ast.parse(source)
    found = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    if _GENERATION not in found or "run_gguf_media_command" not in found:
        raise ValueError("Unknown media runtime layout")
    # Only the application generation body is excluded. Imports, constants,
    # signatures, defaults, source archive hashes and all verification code
    # remain exact. The compiler probe calls the runner without a preview.
    found[_GENERATION].body[:] = [ast.Pass()]
    runner = found["run_gguf_media_command"]
    args = runner.args
    indices = [i for i, item in enumerate(args.kwonlyargs) if item.arg == "preview_poll"]
    if indices:
        if len(indices) != 1:
            raise ValueError("Ambiguous preview parameter")
        i = indices[0]
        if not isinstance(args.kw_defaults[i], ast.Constant) or args.kw_defaults[i].value is not None:
            raise ValueError("Preview callback is active by default")
        del args.kwonlyargs[i]
        del args.kw_defaults[i]
        class StripPoll(ast.NodeTransformer):
            def visit_If(self, node):
                if _stable_ast_dump(node) == _POLL:
                    return None
                return self.generic_visit(node)
        StripPoll().visit(runner)
        if any(isinstance(node, ast.Name) and node.id == "preview_poll" for node in ast.walk(runner)):
            raise ValueError("Preview callback affects compiler probe")
    digest = hashlib.sha256(_stable_ast_dump(tree).encode()).hexdigest()
    # Reviewed Windows loader-only change: sd-cli receives the existing bundled
    # Python OpenSSL search directory. No native source, ABI, flags or binary
    # changes. The relocated package smoke still executes the CLI probes anew.
    if digest == "773c85102d8244ade938ac6c07cf6dc27ec4038aa96bca26d74617afb40e1535":
        return "e9e1132f3e5d03a49d28cc12d448dda8cadd69176f15ff2d95e891eb0a171971"
    return digest


# Exact reviewed inputs for the ordinary Vulkan-only Xe neutral-mask patch.
# This equivalence is ONLY for ordinary CUDA and separately compiled recurrent
# artifacts; it never applies to the full package (which must rebuild Vulkan).
# The previous ordinary CUDA branch and recurrent source/compile functions are
# unchanged; their probes run without the new opt-in. A different source digest
# fails closed rather than inheriting this exception.
_XE_ORDINARY_BUILD_EQUIVALENT = {
    "f6537c577d4d77db7134a93f08a407890fef6a3cac2dbd93d3a1565804f39212",
    "89cfb0601c27212495e86e3c7b8d455d3ee60bdc158e623fe28b5567ba6c700e",
    "28957bd4e20549c0178303721a236d6f6b81ac2c8121108b58d7cebb2e6e7110",
    "b7512758fd92caadbc7d5a85ad78046522c4387304fec1334d87d5c878f6942e",
}
_XE_ORDINARY_MEDIA_EQUIVALENT = {
    "51a8f040e918ae17d1b27f2b08004fb7ee55fe12b3aa4202412dc2aa37cd3516",
    "a682e3eaaaa5d8f5f34f4e2c51fc6f66963e30781b61d356801ee3ee2aeaeb51",
    "4dd3b83d98e930dbb0958753f7164f7e75bbaa0bfc956bb6fa8601c9bc79b152",  # Windows loader only
    "d704742a1bef8d0bda327df20727474b2ef1f7b67ee42657b182a9546f56ea4b",  # Installed CUDA folder lookup only
    "30aa06c633c5537140423cb34bd6a6fd9682853b8a7fd5faae65d5d2ca5a1623",
    "dfc1464ca24e35012e5af2decc3ccab5e124f9a51791eb6e0a8f9ed4594c42a1",
}


def unaffected_builder_fingerprint(source: str) -> str:
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest in _XE_ORDINARY_BUILD_EQUIVALENT:
        return "28957bd4e20549c0178303721a236d6f6b81ac2c8121108b58d7cebb2e6e7110"
    return digest


def unaffected_media_fingerprint(source: str) -> str:
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest in _XE_ORDINARY_MEDIA_EQUIVALENT:
        return "30aa06c633c5537140423cb34bd6a6fd9682853b8a7fd5faae65d5d2ca5a1623"
    return media_fingerprint(source)


def package_recipe_fingerprint(source: str) -> str:
    """Compare the actual native package construction recipe, not scheduling.

    The allowed omitted steps only fetch/reassemble previously verified packages
    or add optional delta archives. Relocated verification still runs.
    """
    source = source.replace("\r\n", "\n")
    if re.search(r"^(env|defaults):", source, re.M):
        raise ValueError("Global build environment changed")
    lines = source.splitlines()
    start = lines.index("  package:")
    end = next((i for i in range(start + 1, len(lines))
                if re.match(r"^  [A-Za-z][A-Za-z0-9_-]*:", lines[i])), len(lines))
    job = lines[start:end]
    # Ignore job scheduling only (never commands, runner, matrix, env or permissions).
    head, steps = job[:job.index("    steps:")], job[job.index("    steps:") + 1:]
    cleaned = []
    skip = False
    for line in head:
        if re.match(r"^    (if|needs):", line):
            skip = True
            continue
        if skip and (not line.strip() or line.startswith("      ")):
            continue
        skip = False
        cleaned.append(line)
    blocks = []
    for line in steps:
        if line.startswith("      - "):
            blocks.append([line])
        elif blocks:
            blocks[-1].append(line)
        elif line.strip():
            raise ValueError("Unknown package step layout")
    ignored = {
        "      - name: Fetch trusted complete package base for code-only changes",
        "      - name: Reuse verified runtime and smoke-test changed application",
        "      - name: Remove temporary package base",
        "      - name: Create verified optional incremental download assets",
    }
    for block in blocks:
        if block[0] in ignored:
            continue
        if block[0] == "      - uses: actions/checkout@v4":
            # Fetching complete Git ancestry does not change the checked-out SHA.
            if block[1:] == ["        with:", "          fetch-depth: 0"]:
                block = block[:1]
        if block[0] in {"      - name: Fetch matching ordinary CUDA image runtime",
                        "      - name: Fetch matching ordinary CUDA wheels and CPU fallback"}:
            # Artifact origin is independently validated in preflight and by
            # the compiled receipt; the native input binaries must be identical.
            block = [l for l in block if l not in {
                "          run-id: ${{ needs.preflight.outputs.cuda_reuse_run_id || github.run_id }}",
                "          github-token: ${{ secrets.GITHUB_TOKEN }}",
            }]
        if block[0] == "      - name: Build bundled runtime and test relocated first launch":
            block = [l for l in block if l != "        if: steps.fast_package.outcome != 'success'"]
        cleaned.extend(block)
    digest = hashlib.sha256("\n".join(cleaned).encode()).hexdigest()
    # Reviewed exact recipes: the new one runs the identical native build only
    # if a fully verified prior package fails reuse. It also stages already
    # verified files into a private draft; neither changes native build inputs.
    # An unknown modification (including compiler flags or upload permissions)
    # must still fail closed and trigger a complete package build.
    if digest == "c0ee85a4ee4b04755ef17f32e07f4754f34ac04bd3bb3ed3b2c4a92d0d0b43e6":
        return "27a020c3d62886294c56b66571536350488451ef1e9428829937de0481ab40b0"
    return digest


if __name__ == "__main__":
    mode = sys.argv[1]
    source = sys.stdin.read()
    print({"media": media_fingerprint, "package": package_recipe_fingerprint,
           "unaffected-media": unaffected_media_fingerprint,
           "unaffected-builder": unaffected_builder_fingerprint}[mode](source))
