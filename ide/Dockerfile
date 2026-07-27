# Custom JIA IDE image — a coding-assignment environment.
#
# Preinstalled: Node.js 20 + pnpm (fast JS installs) and Python 3 + pip. The
# candidate can still install ANYTHING their generated code needs on demand
# (pnpm add / pip install -r requirements.txt); we just pre-warm the caches for
# the common libraries so those installs are fast.
#
# Baked in: dark theme, no welcome promo, JIA folder.
FROM codercom/code-server:latest

USER root

# ── Runtimes: Node 20 + Python 3 + build tools ───────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates gnupg build-essential git \
        python3 python3-pip python3-venv \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && ln -sf /usr/bin/python3 /usr/local/bin/python \
    && apt-get clean && rm -rf /var/lib/apt/lists/* \
    # Let candidates `pip install -r requirements.txt` without the PEP-668
    # "externally-managed-environment" error (disposable container).
    && printf '[global]\nbreak-system-packages = true\n' > /etc/pip.conf

# ── Fast package managers + static preview servers ───────────────────────────
# pnpm hard-links from its store → far faster than npm. Hard-links only work
# WITHIN one filesystem, so we keep BOTH the store and node_modules on the
# image's overlay fs (node_modules is NOT a named volume — see docker-compose):
# the warmed store and a project's node_modules share one fs, so installs
# hard-link in a few seconds. prefer-offline: use the store first, skip slow
# network metadata checks.
RUN npm install -g pnpm serve http-server \
    && npm config set prefer-offline true --global \
    && printf 'prefer-offline=true\nstore-dir=node_modules/.pnpm-store\n' > /home/coder/.npmrc \
    && chown coder:coder /home/coder/.npmrc

COPY product/settings.json /home/coder/.local/share/code-server/User/settings.json

# Branding assets (letterpress watermark SVG) + JIA Preview extension source.
COPY branding/ /home/coder/.jia-branding/
COPY extensions/jia-preview/ /home/coder/.jia-ext/jia-preview/

RUN mkdir -p /home/coder/JIA /home/coder/.cache /opt/pnpm-store-warm /home/coder/.jia-nm \
    && chown -R coder:coder /home/coder/.local /home/coder/JIA /home/coder/.cache \
        /home/coder/.jia-branding /home/coder/.jia-ext /opt/pnpm-store-warm /home/coder/.jia-nm

# NOTE: we deliberately do NOT bake per-project template node_modules trees.
# That bloats the image and pre-decides libraries. Instead we WARM the global
# pnpm store (below, as the coder user) so `jia-new` can lay down plumbing and
# run `pnpm install` in ~1s, hard-linked from the store — tiny real disk, and
# any extra library is a fast `pnpm add`. This keeps it a real, blank IDE.

USER coder

# ── The ONLY preview extension: JIA Preview ──────────────────────────────────
# We deliberately do NOT install ReactCanvas or Live Server. Those render/serve
# a raw .jsx/.html file OUTSIDE Vite (ReactCanvas transpiles a single file with
# Babel; Live Server serves static files), so bare npm imports like
# `import 'lucide-react'` and even `import './App.css'` FAIL with
# "Failed to resolve module specifier". The correct way to view a React app is
# the running Vite dev server (which resolves modules), shown INSIDE the IDE by
# JIA Preview (a webview iframe to http://localhost:5173). One preview path only.
RUN mkdir -p /home/coder/.local/share/code-server/extensions \
    && cp -r /home/coder/.jia-ext/jia-preview \
        /home/coder/.local/share/code-server/extensions/jia-preview \
    && echo "extensions: $(ls /home/coder/.local/share/code-server/extensions 2>/dev/null | tr '\n' ' ')"

# Warm the pnpm store with the React/Vite toolchain via one throwaway install
# (the STORE keeps the packages after the project is deleted), then copy the
# warmed store to a fixed BACKUP path (/opt/pnpm-store-warm) that survives into
# the image. Why the backup: at runtime node_modules is a Docker volume (ext4)
# on a DIFFERENT filesystem than the image overlay, and pnpm can only hard-link
# WITHIN one fs. So the entrypoint copies this backup ONTO the volume's own fs
# once; thereafter `pnpm install`/`pnpm add` hard-link from it in ~2s.
# NOTE: no inline (#) comment lines inside this RUN — Docker's \-continuation
# parser can break the && chain around them. `pnpm store path` is the versioned
# dir (.../.pnpm-store/v10); its PARENT is the store-dir, which we back up so the
# v10/ level is preserved for the entrypoint to seed onto the volume.
RUN set -eux \
    && mkdir -p /tmp/warm && cd /tmp/warm \
    && printf '{"name":"warm","private":true,"dependencies":{"react":"18.2.0","react-dom":"18.2.0","express":"4.19.2","cors":"2.8.5"},"devDependencies":{"vite":"5.0.0","@vitejs/plugin-react":"4.0.0"}}' > package.json \
    && pnpm install --prefer-offline \
    && STORE_DIR="$(dirname "$(pnpm store path)")" \
    && mkdir -p /opt/pnpm-store-warm \
    && cp -a "$STORE_DIR"/. /opt/pnpm-store-warm/ \
    && cd / && rm -rf /tmp/warm \
    && ls /opt/pnpm-store-warm \
    && du -sh /opt/pnpm-store-warm

# Warm the pip cache so `pip install -r requirements.txt` is instant (Flask).
# flask-cors is included because full-stack apps (React:5173 → Flask:8055) are
# cross-origin; the candidate's AI adds it to requirements.txt when needed.
RUN python -m pip install --user --no-warn-script-location --break-system-packages \
        flask flask-cors requests ; true

USER root
# `jia-new <vite-react|flask>` — lay down minimal build plumbing (NOT a copied
# node_modules tree) and install base deps from the warm store. The AI writes the
# actual app and `pnpm add`/`pip install`s whatever libraries it needs.
COPY jia-new /usr/local/bin/jia-new
RUN chmod +x /usr/local/bin/jia-new

# ── Native JIA branding (NO injection / NO layout shift) ─────────────────────
# 1) product.json: rebrand the product NAME (window title / tab / About dialog).
#    Merge in place so we keep code-server's commit/quality/extensionsGallery.
# 2) letterpress SVGs: overwrite the hardcoded empty-editor watermark with the
#    JIA logo (the che-code technique). find-based so a version reshuffle of the
#    minified out/ layout doesn't silently no-op.
RUN set -e; \
    PJ="/usr/lib/code-server/lib/vscode/product.json"; \
    if [ -f "$PJ" ]; then \
      python3 -c "import json;p='$PJ';d=json.load(open(p));d['nameShort']='JIA IDE';d['nameLong']='JIA IDE';json.dump(d,open(p,'w'),indent=2);print('product.json rebranded')"; \
    fi; \
    n=0; \
    for f in $(find /usr/lib/code-server -name 'letterpress-light.svg' -o -name 'letterpress-dark.svg' -o -name 'letterpress-hcLight.svg' -o -name 'letterpress-hcDark.svg' 2>/dev/null); do \
      cp /home/coder/.jia-branding/letterpress.svg "$f"; n=$((n+1)); \
    done; \
    echo "JIA watermark applied to $n letterpress SVGs"

USER coder
