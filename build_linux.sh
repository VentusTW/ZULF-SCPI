set -euo pipefail

src=${1:-/src}
out=${2:-/out}
work=$(mktemp -d)
cp -r "$src/zulf_nmr" "$work/"
cd "$work"
version=$(sed -n 's/^VERSION = "\([^"]*\)".*/\1/p' zulf_nmr/version.py)
build=$(sed -n 's/^BUILD = \([0-9]*\).*/\1/p' zulf_nmr/version.py)
assets="$work/zulf_nmr/gui/assets"

pyi-makespec --onefile --name ZULF-SCPI --paths . --specpath . \
    --add-data "$assets:zulf_nmr/gui/assets" \
    --collect-data vispy --collect-submodules vispy --collect-submodules OpenGL \
    --hidden-import pyopengltk --exclude-module vispy.testing --hidden-import PIL._tkinter_finder \
    --hidden-import vtkmodules.util.numpy_support --hidden-import vtkmodules.vtkInteractionStyle \
    --hidden-import vtkmodules.vtkRenderingFreeType --hidden-import vtkmodules.vtkRenderingOpenGL2 \
    zulf_nmr/gui/__main__.py
sed -i '/^pyz = PYZ/i a.binaries = [b for b in a.binaries if b[0] not in ("libstdc++.so.6", "libgcc_s.so.1")]' \
    ZULF-SCPI.spec
python -m PyInstaller --noconfirm --clean --log-level WARN --distpath dist --workpath build ZULF-SCPI.spec

name="ZULF-SCPI-$version.$build-linux-x86_64"
mkdir -p "$name"
cp dist/ZULF-SCPI "$name/"
chmod +x "$name/ZULF-SCPI"
for folder in config data; do
    mkdir -p "$name/$folder"
    cp -r "zulf_nmr/$folder/." "$name/$folder/"
done
rm -rf "$name/data/results"
find "$name" -name __pycache__ -type d -exec rm -rf {} +
tar -czf "$out/$name.tar.gz" "$name"
echo "Done: $name.tar.gz"
