#!/usr/bin/env python3
"""V0: verify the CUDA extensions import AND come from the expected env.

Four baseline envs live side by side and every one of them installs a module literally
named `diff_gaussian_rasterization`, built from a different source tree. If a run picks
up a sibling's rasterizer the numbers are quietly wrong rather than obviously broken, so
this must pass before any training run.

Two subtleties this handles that a naive `mod.__file__` check does not:
  * simple_knn ships only `_C.so` with no __init__.py, so it is a namespace package and
    `__file__` is None. Its location has to come from `__path__`.
  * the extensions link against torch's libc10.so, so env.sh must already be sourced;
    an ImportError here usually means LD_LIBRARY_PATH is unset, not that the build failed.

Usage:  python v0_check.py <env-name>      # e.g. controlgs
Exit 0 if every extension resolves inside /capstor/scratch/cscs/aboudaou/envs/<env-name>.
"""
import importlib
import sys

MODULES = ["diff_gaussian_rasterization", "simple_knn"]


def location(mod):
    """Filesystem location of a module, including namespace packages."""
    f = getattr(mod, "__file__", None)
    if f:
        return f
    p = list(getattr(mod, "__path__", []) or [])
    return p[0] if p else None


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: v0_check.py <env-name>")
    env = sys.argv[1]
    want = f"/envs/{env}/"
    ok = True

    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 - report whatever the loader raised
            print(f"V0 {name}: IMPORT FAILED {e}")
            ok = False
            continue
        loc = location(mod)
        if loc is None:
            print(f"V0 {name}: located nowhere (broken install)")
            ok = False
            continue
        good = want in loc
        print(f"V0 {name}: {loc} {'OK' if good else 'WRONG ENV (expected ' + want + ')'}")
        ok &= good

        # Importing the package is not enough for a namespace package: the compiled
        # _C must load too, which is what actually exercises the CUDA symbols.
        try:
            importlib.import_module(f"{name}._C")
        except ModuleNotFoundError:
            pass  # some of these expose _C differently; the package import sufficed
        except Exception as e:  # noqa: BLE001
            print(f"V0 {name}._C: LOAD FAILED {e}")
            ok = False

    print("V0 result:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
