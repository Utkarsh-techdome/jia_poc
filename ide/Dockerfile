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
# pnpm hard-links from its store → far faster than npm for ANY package. We keep
# pnpm's DEFAULT store location; the store persists inside the image so warmed
# packages are available. prefer-offline: use the store first and skip slow
# network metadata checks — turns a ~60s install into ~6s when cached.
RUN npm install -g pnpm serve http-server \
    && npm config set prefer-offline true --global \
    && printf 'prefer-offline=true\n' > /home/coder/.npmrc \
    && chown coder:coder /home/coder/.npmrc

COPY product/settings.json /home/coder/.local/share/code-server/User/settings.json

# Branding assets (letterpress watermark SVG) + JIA Preview extension source.
COPY branding/ /home/coder/.jia-branding/
COPY extensions/jia-preview/ /home/coder/.jia-ext/jia-preview/

RUN mkdir -p /home/coder/JIA /home/coder/.cache \
    && chown -R coder:coder /home/coder/.local /home/coder/JIA /home/coder/.cache \
        /home/coder/.jia-branding /home/coder/.jia-ext

# ── Ready-to-run templates (node_modules PRE-INSTALLED) ──────────────────────
# The real cost is the npm-registry resolve over a slow network. We eliminate it
# entirely: bake COMPLETE projects with node_modules already present, so
# scaffolding a project = a fast local copy, and `pnpm dev` runs immediately —
# ZERO install, network-independent. Templates live in /opt/templates.
COPY templates/ /opt/templates/
RUN chown -R coder:coder /opt/templates

USER coder

# ── Preinstalled VS Code extensions (from Open VSX, code-server's default) ───
# React Canvas: live React component preview. Live Server: static preview.
# JIA Preview: our in-editor app webview (see extensions/jia-preview).
RUN code-server --install-extension debabrata100.reactcanvas \
    ; code-server --install-extension ms-vscode.live-server \
    ; cp -r /home/coder/.jia-ext/jia-preview \
        /home/coder/.local/share/code-server/extensions/jia-preview \
    ; echo "extensions: $(ls /home/coder/.local/share/code-server/extensions 2>/dev/null | tr '\n' ' ')"

# Install node_modules INTO the React template so it runs with zero install.
RUN cd /opt/templates/vite-react && pnpm install 2>&1 | tail -1 \
    && echo "vite-react ready: $(du -sh node_modules | cut -f1)"

# Warm the pip cache so `pip install -r requirements.txt` is instant (Flask).
RUN python -m pip install --user --no-warn-script-location --break-system-packages \
        flask requests ; true

USER root
# `jia-new <vite-react|flask>` — scaffold a ready project
# into the current dir by copying a template (node_modules and all). Instant.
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
