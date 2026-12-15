Set-Location $PSScriptRoot

$image = "zulf-scpi-linux-build"
$out = Join-Path $PSScriptRoot "exe-linux"
New-Item -ItemType Directory -Force $out | Out-Null

@'
FROM python:3.11-slim-bullseye
RUN printf 'deb http://archive.debian.org/debian bullseye main\ndeb http://archive.debian.org/debian-security bullseye-security main\n' > /etc/apt/sources.list && apt-get -o Acquire::Check-Valid-Until=false update && apt-get install -y --no-install-recommends binutils fontconfig fonts-dejavu-core \
    libegl1 libfreetype6 libgl1 libgl1-mesa-dri libice6 libsm6 libtk8.6 libx11-6 libxcursor1 libxext6 libxfixes3 \
    libxft2 libxrender1 libxt6 xauth xvfb && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.4.6 matplotlib==3.11.2 pillow==12.3.0 pyserial==3.5 vispy==0.17.0 \
    PyOpenGL==3.1.10 pyopengltk==0.0.4 vtk==9.7.2 pyinstaller==6.22.3
'@ | docker build -t $image -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

docker run --rm -v "${PSScriptRoot}:/src:ro" -v "${out}:/out" $image bash -c "tr -d '\r' < /src/build_linux.sh | bash"
exit $LASTEXITCODE
