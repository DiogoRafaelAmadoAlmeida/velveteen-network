# The runtime is already built. Do not rewrite shebangs, strip libraries, add
# build-id links, byte-compile Python or export virtual provides for bundled code.
%global debug_package %{nil}
%global __os_install_post %{nil}
%global _build_id_links none
%global _binary_payload w5.zstdio

Name: velveteen-network
Version: %{app_version}
Release: 1
Summary: Chat with and train a shared language model through Holochain
License: MIT
URL: https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network
BuildArch: x86_64
AutoReqProv: no
Requires: glibc >= 2.34, libgcc, libstdc++, libgomp, procps-ng
Requires: alsa-lib, at-spi2-core, cairo, cups-libs, dbus-libs, expat, glib2, gtk3
Requires: libX11, libXcomposite, libXdamage, libXext, libXfixes, libXrandr
Requires: libxcb, libxkbcommon, mesa-libgbm, nspr, nss, pango, systemd-libs

%description
Join Velveteen Network to run one shared model across computers.
Online chat shares model layers and computation through Holochain.
The application includes its Python, Node.js and Holochain runtimes.

%install
cp -a "%{_topdir}/stage/opt" "%{_topdir}/stage/usr" "%{buildroot}/"

%files
%defattr(-,root,root,-)
/opt/velveteen-network
/usr/bin/velveteen-network
/usr/share/applications/velveteen-network.desktop
/usr/share/pixmaps/velveteen-network.png
