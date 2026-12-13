from playwright.sync_api import sync_playwright
import urllib.request

# 1. Test favicon HTTP response
try:
    resp = urllib.request.urlopen('http://localhost:8000/favicon.ico')
    print('Favicon response:', resp.status, resp.headers.get('content-type'), len(resp.read()), 'bytes')
except Exception as e:
    print('Favicon error:', e)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width': 1366, 'height': 768})
    
    # 1. Login page with new logo
    page.goto('http://localhost:8000/login')
    page.wait_for_timeout(800)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/login_with_logo.png')
    print('Login screenshot saved.')

    # Do login
    page.fill('#username', 'admin')
    page.fill('#password', 'admin123')
    page.click('#login-btn')
    page.wait_for_timeout(1000)

    # 2. Home View Selector with new logo
    page.goto('http://localhost:8000/')
    page.wait_for_timeout(800)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/home_with_logo.png')
    print('Home screenshot saved.')

    # 3. Kiosk View with new logo
    page.goto('http://localhost:8000/kiosk')
    page.wait_for_timeout(800)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/kiosk_with_logo.png')
    print('Kiosk screenshot saved.')

    # 4. Dashboard View with new logo
    page.goto('http://localhost:8000/dashboard')
    page.wait_for_timeout(800)
    page.screenshot(path=r'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/dashboard_with_logo.png')
    print('Dashboard screenshot saved.')

    browser.close()
