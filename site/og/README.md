# Open Graph card

`og-siliquant.html` is the source of `docs/assets/og-siliquant.png` (1200 by 630, the size link previews use). It loads the family tokens and fonts from `docs/assets/`.

To re-render, open it in Chromium at a 1200 by 630 viewport and save a screenshot, for example with Playwright:

```js
const { chromium } = require('playwright');
const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 1200, height: 630 } });
await p.goto('file://' + process.cwd() + '/site/og/og-siliquant.html');
await p.evaluate(() => document.fonts.ready);
await p.screenshot({ path: 'docs/assets/og-siliquant.png' });
await b.close();
```
