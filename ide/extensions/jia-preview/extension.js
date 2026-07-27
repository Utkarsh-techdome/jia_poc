// JIA Preview — open the candidate's running app INSIDE the IDE as an editor
// tab (a webview iframe), so they never leave the proctored IDE. No URL bar.
//
// Points at the exposed dev-server port on localhost (5173 React/Vite,
// 8055 static/Flask, 8000 FastAPI, 3001 node). The webview loads
// http://localhost:<port> directly (NOT code-server's /proxy/, which blanks
// out Vite apps).
const vscode = require("vscode");

const COMMON_PORTS = [
  { label: "5173 — React / Vite", port: 5173 },
  { label: "8055 — Static / Flask", port: 8055 },
  { label: "8000 — FastAPI / API", port: 8000 },
  { label: "3001 — Node server", port: 3001 },
];

let panel = null;

function html(port) {
  const url = `http://localhost:${port}`;
  const nonce = String(Date.now());
  return `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<meta http-equiv="Content-Security-Policy"
  content="default-src 'none'; frame-src http://localhost:* http://127.0.0.1:*; style-src 'unsafe-inline'; script-src 'nonce-${nonce}';" />
<style>
  html,body { margin:0; height:100%; background:#fff; }
  .bar { font: 12px system-ui; padding:6px 10px; background:#0f1626; color:#9fb0cc; }
  .bar b { color:#fff; }
  iframe { width:100%; height:calc(100% - 30px); border:0; }
  .err { padding:20px; font:14px system-ui; color:#556; }
</style>
</head>
<body>
  <div class="bar">▸ <b>JIA Preview</b> — ${url} &nbsp;·&nbsp; run your dev server first (e.g. <b>pnpm dev</b>)</div>
  <iframe src="${url}" id="f"></iframe>
  <script nonce="${nonce}">
    // If the app isn't up yet, the iframe just shows the browser's connection
    // error; the candidate runs their dev server then clicks JIA Preview again.
  </script>
</body>
</html>`;
}

function openPreview(port) {
  if (!panel) {
    panel = vscode.window.createWebviewPanel(
      "jiaPreview",
      "JIA Preview",
      vscode.ViewColumn.Beside,
      { enableScripts: true, retainContextWhenHidden: true }
    );
    panel.onDidDispose(() => { panel = null; });
  }
  panel.title = `JIA Preview :${port}`;
  panel.webview.html = html(port);
  panel.reveal(vscode.ViewColumn.Beside);
}

function activate(context) {
  context.subscriptions.push(
    vscode.commands.registerCommand("jia.preview", () => openPreview(5173))
  );
  context.subscriptions.push(
    vscode.commands.registerCommand("jia.previewPort", async () => {
      const pick = await vscode.window.showQuickPick(
        COMMON_PORTS.map((p) => p.label).concat("Custom…"),
        { placeHolder: "Which port is your app running on?" }
      );
      if (!pick) return;
      if (pick === "Custom…") {
        const v = await vscode.window.showInputBox({ prompt: "Port number", value: "5173" });
        const port = parseInt(v || "", 10);
        if (port) openPreview(port);
      } else {
        const found = COMMON_PORTS.find((p) => p.label === pick);
        if (found) openPreview(found.port);
      }
    })
  );
}

function deactivate() {}

module.exports = { activate, deactivate };
