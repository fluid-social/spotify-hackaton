// Render report.html to PDF. Usage: node report_train2/render.js [screenshotDir]
const path = require('path');
const { chromium } = require('playwright');

(async () => {
  const shots = process.argv[2];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.goto('file://' + path.join(__dirname, 'report.html'));
  await page.waitForLoadState('networkidle');
  await page.pdf({ path: path.join(__dirname, 'EDA_Chart_Report_train2.pdf'), width: '1280px', height: '720px', printBackground: true });

  // Report any element that runs into the footer area
  const issues = await page.evaluate(() => [...document.querySelectorAll('.slide')].map((s, i) => {
    const r = s.getBoundingClientRect();
    const bad = [];
    s.querySelectorAll('*').forEach(e => {
      const q = e.getBoundingClientRect();
      if (q.height > 0 && !e.closest('.footer') && !e.closest('.bars') && q.bottom > r.bottom - 34) bad.push(e.tagName + ':' + Math.round(q.bottom - r.top));
    });
    return [i + 1, bad.slice(0, 3)];
  }).filter(x => x[1].length));
  console.log('overflow:', JSON.stringify(issues));

  if (shots) {
    const slides = await page.$$('.slide');
    for (let i = 0; i < slides.length; i++) await slides[i].screenshot({ path: path.join(shots, `s${i + 1}.png`) });
  }
  await browser.close();
})();
