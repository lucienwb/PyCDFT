#!/usr/bin/env python3
# Copyright 2026 The PyCDFT Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
compare_dat.py -- compare two .dat dumps section by section.

    python compare_dat.py reference.dat new.dat [tol]

Reports max|difference| per section instead of a binary diff, so that
tolerance-level changes (e.g. CG rtol=1e-7 vs a direct solve) are visible as
numbers rather than as a wall of mismatching lines.
Exit status 0 if every section is within tol, 1 otherwise.
"""
import sys
import numpy as np


def load(fname):
    """Parse '# name ...' headers followed by numeric rows."""
    sections, name, rows = {}, None, []
    for line in open(fname):
        if line.startswith('#'):
            if name is not None and rows:
                sections[name] = np.array(rows)
                rows = []
            # ignore pure comment lines that carry no data section
            name = line[1:].split('shape')[0].strip()
        elif line.strip():
            try:
                rows.append([float(x) for x in line.split()])
            except ValueError:
                pass
    if name is not None and rows:
        sections[name] = np.array(rows)
    return sections


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    ref, new = load(sys.argv[1]), load(sys.argv[2])
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6

    bad = False
    for k in ref:
        if k not in new:
            print(f"MISSING in new: {k}")
            bad = True
            continue
        a, b = ref[k], new[k]
        if a.shape != b.shape:
            print(f"SHAPE differs: {k}: {a.shape} vs {b.shape}")
            bad = True
            continue
        d = np.abs(a - b).max()
        # scale the relative measure by the LARGEST element of the section:
        # element-wise ratios are meaningless where the reference is ~0
        # (a 1e-9 difference on a 1e-8 entry is 10% but physically irrelevant)
        scale = max(np.abs(a).max(), 1e-30)
        flag = '   <-- EXCEEDS TOL' if d > tol else ''
        if d > tol:
            bad = True
        print(f"{k:52s} max|d| = {d:.3e}  rel to |max| = {d/scale:.3e}{flag}")

    extra = [k for k in new if k not in ref]
    for k in extra:
        print(f"EXTRA in new: {k}")

    print("\nRESULT:", "MISMATCH" if bad else f"all sections within {tol:g}")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
