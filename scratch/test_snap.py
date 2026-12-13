from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width': 1366, 'height': 768})
    
    # 1. Login
    page.goto('http://localhost:8000/login')
    page.fill('#username', 'admin')
    page.fill('#password', 'admin123')
    page.click('#login-btn')
    page.wait_for_timeout(1500)

    # 2. Home / View Selector
    page.goto('http://localhost:8000/')
    page.wait_for_timeout(1000)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/home_updated.png')
    print('Home screenshot saved.')

    # 3. Kiosk View
    page.goto('http://localhost:8000/kiosk')
    page.wait_for_timeout(1000)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/kiosk_redesigned.png')
    print('Kiosk screenshot saved.')

    # 4. Dashboard Tab 2 (Live CV & Enrolled Profiles)
    page.goto('http://localhost:8000/dashboard')
    page.wait_for_timeout(1000)
    page.click('#btn-tab-camera')
    page.wait_for_timeout(1000)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/dashboard_camera_tab2.png')
    print('Dashboard Tab 2 screenshot saved.')

    browser.close()
