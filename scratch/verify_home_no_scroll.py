import asyncio
from playwright.async_api import async_playwright

async def check():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        # Test on standard laptop resolution 1366x768
        page = await browser.new_page(viewport={'width': 1366, 'height': 768})
        
        # Login
        await page.goto('http://localhost:8000/login')
        await page.fill('#username', 'admin')
        await page.fill('#password', 'admin123')
        await page.click('button[type="submit"]')
        await page.wait_for_timeout(1000)
        
        # Navigate to home
        await page.goto('http://localhost:8000/')
        await page.wait_for_timeout(1000)
        
        # Check scroll properties
        scroll_height = await page.evaluate("() => document.documentElement.scrollHeight")
        client_height = await page.evaluate("() => document.documentElement.clientHeight")
        body_overflow = await page.evaluate("() => window.getComputedStyle(document.body).overflow")
        
        print(f"Viewport Height: 768px")
        print(f"Document ScrollHeight: {scroll_height}px, ClientHeight: {client_height}px")
        print(f"Body Overflow: {body_overflow}")
        print(f"Is scrollable? {scroll_height > client_height}")
        
        save_path = 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/home_no_scroll.png'
        await page.screenshot(path=save_path)
        print(f"Screenshot saved to: {save_path}")
        
        await browser.close()

if __name__ == '__main__':
    asyncio.run(check())
