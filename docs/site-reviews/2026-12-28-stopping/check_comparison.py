"""Check the offline comparison with Playwright and a local Chromium executable."""
import argparse
from math import exp, isclose
from pathlib import Path
from playwright.sync_api import sync_playwright


def reference(action):
    def reward(u):
        return -0.5 * (u - 1) ** 2

    advantage = reward(action) + 1

    def clipped(mu):
        ratio = exp(-0.5 * ((action - mu) ** 2 - action ** 2))
        return min(ratio * advantage, min(1.2, max(0.8, ratio)) * advantage)

    def slope(fn):
        h = 1e-5
        return (fn(h) - fn(-h)) / (2 * h)

    return (action, reward(action), advantage,
            slope(lambda mu: reward(action + mu)), slope(clipped))


def check_values(page, action):
    fields = page.locator('[role=status] strong').all_text_contents()
    numbers = [float(v.split()[0].replace('−', '-')) for v in fields]
    expected = reference(action)
    assert len(numbers) == len(expected)
    for actual, target in zip(numbers, expected):
        assert isclose(actual, target, abs_tol=1e-7), (action, actual, target)
    for field, gradient in zip(fields[-2:], expected[-2:]):
        direction = '不动' if abs(gradient) < 1e-7 else '向右' if gradient > 0 else '向左'
        assert field.endswith(direction), (action, field)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--page', type=Path, default=Path(__file__).with_name('comparison.html'))
    parser.add_argument('--chrome', default='/usr/bin/google-chrome')
    options = parser.parse_args()
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=options.chrome,
                                     args=['--disable-gpu', '--renderer-process-limit=2'])
        for enabled in (False, True):
            page = browser.new_page(offline=True, has_touch=True, java_script_enabled=enabled)
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.on('request', lambda r: errors.append(r.url) if r.url.startswith('http') else None)
            page.set_default_timeout(4000)
            page.goto(options.page.resolve().as_uri())
            slider = page.locator('#move')
            check_values(page, 2)
            assert slider.is_visible() == enabled
            for summary in page.locator('summary').all():
                summary.press('Enter')
            assert page.locator('details[open]').count() == 2
            for width in (320, 390, 768, 1440):
                page.set_viewport_size({'width': width, 'height': 844})
                for font in (100, 200):
                    page.evaluate("v => document.documentElement.style.fontSize = v + '%'", font)
                    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
                    if enabled:
                        for button in page.locator('button').all():
                            button.tap()
                            check_values(page, int(button.get_attribute('value')))
                            assert button.get_attribute('aria-pressed') == 'true'
            if enabled:
                slider.press('Home')
                for i in range(-20, 31):
                    if i != -20:
                        slider.press('ArrowRight')
                    check_values(page, i / 10)
                page.emulate_media(media='print')
                assert not slider.is_visible()
                check_values(page, 3)
                page.emulate_media(media='screen')
                assert slider.is_visible() and slider.input_value() == '3'
            page.close()
        browser.close()
    assert not errors, errors
    print('51 finite differences, 40 touch choices, 16 layouts and print state passed')


if __name__ == '__main__':
    main()
