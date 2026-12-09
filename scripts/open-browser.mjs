import http from 'node:http';
import { exec, execFile } from 'node:child_process';

const targetUrl = process.argv[2] || `http://localhost:${process.env.PORT || 3000}`;
const healthUrl =
  targetUrl.replace(/\/$/, '').replace('://localhost', '://127.0.0.1') + '/api/health';
const deadline = Date.now() + 90_000;

function launchBrowser(url) {
  if (process.platform === 'win32') {
    exec(`start "" "${url}"`, { windowsHide: true }, (err) => {
      if (err) {
        execFile(
          'rundll32.exe',
          ['url.dll,FileProtocolHandler', url],
          { windowsHide: true },
          () => {
            setTimeout(() => process.exit(0), 500);
          }
        );
      } else {
        setTimeout(() => process.exit(0), 500);
      }
    });
    return;
  }

  const opener = process.platform === 'darwin' ? 'open' : 'xdg-open';
  execFile(opener, [url], () => {
    setTimeout(() => process.exit(0), 500);
  });
}

function poll() {
  if (Date.now() > deadline) {
    process.exit(0);
  }

  const req = http.get(healthUrl, (res) => {
    res.resume();
    if (res.statusCode === 200) {
      setTimeout(() => launchBrowser(targetUrl), 250);
    } else {
      setTimeout(poll, 350);
    }
  });

  req.on('error', () => {
    setTimeout(poll, 350);
  });

  req.setTimeout(1500, () => {
    req.destroy();
    setTimeout(poll, 350);
  });
}

poll();
