// Run with Playwright and Chrome against a Studio library containing a song
// with at least three lines of lyrics and one non-lyrical work.
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function checkLyrics() {
    const browser = await chromium.launch({channel:'chrome', headless:true});
    try {
        const page = await browser.newPage({viewport:{width:1360, height:860}});
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        await page.goto(new URL('/studio', process.argv[2]).href);
        await page.waitForSelector('.online');
        const [song, other] = await page.evaluate(() => [
            jobs.find(j => ready(j) && songLines(j).length >= 3)?.id,
            jobs.find(j => ready(j) && !songLines(j).length)?.id
        ]);
        assert(song && other, 'Need one vocal song and one non-lyrical work');
        const cover = id => page.locator('[data-id="' + id + '"] .cover');
        await cover(song).click();
        await page.waitForSelector('#lyricView');
        await page.waitForFunction(() => !document.getElementById('syncStatus').textContent.includes('…'));
        await page.click('#play');
        await page.click('#expandLyrics');
        assert(await page.isVisible('main.expanded'));
        const middle = await page.evaluate(() => Math.floor(lyricState.lines.length / 2));
        await page.locator('[data-line="' + middle + '"]').click();
        await page.waitForFunction(i => lyricState.index === i && !player.paused, middle);
        await page.click('#play');
        await page.click('#later');
        assert.equal(await page.innerText('#offset'), '+0.5 s');
        await page.click('#offset');
        await page.keyboard.press('Escape');
        await page.evaluate(() => { player.currentTime = 0; });
        await page.waitForFunction(() => lyricState.index <= 0);
        await page.setViewportSize({width:390, height:844});
        await page.click('#lyricToggle');
        await page.waitForSelector('#detail');
        await page.click('#lyricToggle');
        await page.waitForSelector('#lyricView');
        assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
        await page.click('[data-pane="library"]');
        await cover(other).click();
        assert(await page.isHidden('#lyricToggle'));
        assert(await page.isHidden('#lyricView'));
        assert.deepEqual(errors, []);
    } finally {
        await browser.close();
    }
}
checkLyrics().catch(error => { console.error(error); process.exitCode = 1; });
