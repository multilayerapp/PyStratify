"""OpenSANS under GNU Octave: verify the hand-downloaded source, build an Octave-ready copy, run (benchmarks/MATRIX.md).

    python benchmarks/opensans_octave.py        # verifies, builds, runs a gold sphere as a smoke test

OpenSANS (Mystilidis, Zheng & Vandenbosch, Comput. Phys. Commun. 284, 108609 (2023); GPL-3.0) is a MATLAB code
for plane waves on multilayered films, cylinders and spheres of local and hydrodynamic (hard-wall) media, by
S-matrices of the interfaces. Its archive (doi:10.17632/hmk224xngb.1) answers scripts with a browser check, so
it is downloaded by hand: put ``OpenSANS.zip``, or the ``OpenSANS`` folder unpacked from it, in
``$OPENSANS_HOME`` (default ``~/.local/share/opensans``). The zip is checked against the SHA-256 the archive
publishes and the ``.m`` files against the digest below; neither is modified.

``build`` writes ``OpenSANS-octave`` beside them, a copy that GNU Octave (11.3 tested) runs. MATLAB is not needed.
The changes, none of which touches a formula of the physics:

1. ``eye( n )`` minus a stack of matrices is ``full( eye( n ) )``: Octave's diagonal matrices do not broadcast.
2. ``multinv.m``, the third-party helper that inverts every slice of a stack through one sparse LU solve, is replaced
   by an LU solve of each slice. The slices hold exp(+-Im k_L r) side by side, so they look singular though the solve is
   accurate: MATLAB returns the sparse solution with a warning, Octave returns zeros. (``inv``, with or without scaled
   rows and columns, is no substitute: its rounding errors fill entries that vanish at normal incidence.)
3. Only the solver's folders are copied, re-encoded in UTF-8, without ``material.m`` (tables of local gold), whose
   name shadows an Octave function.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import zipfile

URL = "https://doi.org/10.17632/hmk224xngb.1"
ZIP_SHA256 = "b8f0faa4c9ec5662463cbdc7ef56909c51ed773180daaa1765af90850f2559c2"  # published by the archive
SOURCE_SHA256 = "4e915a6e84da5c7056b3b5160ececccd22f68cc070309e93ca50c74838740e1b"  # of the .m files used
FOLDERS = ("0_math", "1_solver", "2_material", "3_particle")
BUILD_VERSION = "2"  # bump when the transformations change
HOME = pathlib.Path(os.environ.get("OPENSANS_HOME", pathlib.Path.home() / ".local" / "share" / "opensans"))
OCTAVE = os.environ.get("OCTAVE", shutil.which("octave-cli") or shutil.which("octave") or "octave-cli")

EYE = [("0_math/2_matrix_operations/2_Redheffer_Star_Product/concat.m", ("eye( n0 )", "eye( n1 )")),
       ("1_solver/2_fields/0_near_field/1_intermediate_layers_s_matrix/coefflayer.m", ("eye( n )", "eye( n )")),
       ("1_solver/2_fields/0_near_field/1_intermediate_layers_s_matrix/coeff2.m", ("eye( n0 )", "eye( n1 )"))]
MULTINV = """function X = multinv( M )
%  MULTINV - inverse of every m x m slice of M by its LU factors.
sn = size( M );  X = zeros( sn );
for q = 1 : prod( sn( 3 : end ) )
  [ L, U, P ] = lu( M( :, :, q ) );
  X( :, :, q ) = U \\ ( L \\ P );
end
end
"""


def available():
    """True when Octave and a copy of OpenSANS are both here."""
    return bool(shutil.which(OCTAVE)) and ((HOME / "OpenSANS").is_dir() or (HOME / "OpenSANS.zip").exists())


def _files(root):
    return [p for f in FOLDERS for p in sorted((root / f).rglob("*.m")) if "Testing" not in p.parts]


def _digest(root):
    total = hashlib.sha256()
    for path in _files(root):
        total.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return total.hexdigest()


def fetch():
    """The OpenSANS folder, unpacked from the verified zip if need be, its .m files checked."""
    root, archive = HOME / "OpenSANS", HOME / "OpenSANS.zip"
    if not root.is_dir():
        if not archive.exists():
            raise FileNotFoundError(f"download OpenSANS.zip by hand from {URL} into {HOME}")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != ZIP_SHA256:
            raise RuntimeError(f"{archive}: SHA-256 {digest} is not the archived one ({ZIP_SHA256})")
        with tempfile.TemporaryDirectory(dir=HOME) as scratch, zipfile.ZipFile(archive) as z:
            z.extractall(scratch)
            demo = next(p for p in pathlib.Path(scratch).rglob("demo_sphere.m") if "__MACOSX" not in p.parts)
            shutil.move(str(demo.parent), str(root))
    digest = _digest(root)
    if digest != SOURCE_SHA256:
        raise RuntimeError(f"{root}: the .m files' digest {digest} is not the expected one ({SOURCE_SHA256})")
    return root


def build():
    """Path of the Octave-ready copy, built from the verified source if it is not current."""
    source, target = fetch(), HOME / "OpenSANS-octave"
    stamp = target / ".build"
    if stamp.exists() and stamp.read_text() == f"{SOURCE_SHA256} {BUILD_VERSION}":
        return target
    if target.exists():
        shutil.rmtree(target)
    for path in _files(source):
        if path.name == "material.m":
            continue
        copy = target / path.relative_to(source)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(path.read_bytes().decode("latin-1"), encoding="utf-8")
    for relative, names in EYE:
        path = target / relative
        text = path.read_text(encoding="utf-8")
        for name in sorted(set(names)):
            if text.count(f"multinv( {name} -") != names.count(name):
                raise RuntimeError(f"{relative}: the lines to patch are not those expected")
            text = text.replace(f"multinv( {name} -", f"multinv( full( {name} ) -")
        path.write_text(text, encoding="utf-8")
    (target / "0_math/2_matrix_operations/1_matrix_inversion/multinv.m").write_text(MULTINV)
    stamp.write_text(f"{SOURCE_SHA256} {BUILD_VERSION}")
    return target


def run(script, timeout=600):
    """Run MATLAB-language ``script`` with OpenSANS on the path; returns Octave's standard output."""
    root = build()
    with tempfile.TemporaryDirectory() as scratch:
        path = pathlib.Path(scratch) / "job.m"
        path.write_text(f"warning( 'off', 'Octave:nearly-singular-matrix' );\naddpath( genpath( '{root}' ) );\n{script}\n")
        done = subprocess.run([OCTAVE, "--no-gui", "--quiet", "--no-init-file", str(path)], cwd=scratch,
                              capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"Octave failed:\n{done.stderr[-4000:]}")
    return done.stdout


if __name__ == "__main__":
    print(run("""global nn ndir nenei;  nn = 1;  ndir = 1;  nenei = 1;
m = { materialconst( 1, 520 ), materialnlocal( 'Au', 520, 'LD' ) };
[ ~, b ] = multilayer( zeros( 3, 1 ), ones( 3, 1 ), multiIF( 10, m, [ 2, 1 ], [ 1, 0 ] ), [], [], 'spherical' );
printf( 'gold sphere, 10 nm, 520 nm: electric dipole T = %.12g %+.12gi\\n', real( b( 1 ) ), imag( b( 1 ) ) );"""))
