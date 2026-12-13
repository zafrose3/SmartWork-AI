from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width': 1366, 'height': 768})
    
    # Login
    page.goto('http://localhost:8000/login')
    page.fill('#username', 'admin')
    page.fill('#password', 'admin123')
    page.click('#login-btn')
    page.wait_for_timeout(1000)

    # Dashboard Fleet View
    page.goto('http://localhost:8000/dashboard')
    page.wait_for_timeout(1500)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/dashboard_no_emojis.png')
    print('Dashboard clean screenshot saved.')

    # Dashboard Tab 2 View
    page.click('#btn-tab-camera')
    page.wait_for_timeout(1000)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/dashboard_tab2_no_emojis.png')
    print('Dashboard tab 2 clean screenshot saved.')

    browser.close()
