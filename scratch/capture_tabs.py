import asyncio
import os
from playwright.async_api import async_playwright

async def capture():
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={'width': 1400, 'height': 900})
        
        # 1. Login
        print("Navigating to login...")
        await page.goto('http://localhost:8000/login')
        await page.fill('#username', 'admin')
        await page.fill('#password', 'admin123')
        await page.click('button[type="submit"]')
        await page.wait_for_timeout(1200)
        
        # 2. Go to Dashboard
        print("Navigating to dashboard...")
        await page.goto('http://localhost:8000/dashboard')
        await page.wait_for_timeout(2000)
        
        # 3. Screenshot Fleet tab
        fleet_path = 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/dashboard_fleet_clean.png'
        await page.screenshot(path=fleet_path, full_page=True)
        print(f"Captured Fleet Tab -> {fleet_path}")
        
        # 4. Click Camera tab
        btn = await page.query_selector('#btn-tab-camera')
        if btn:
            await btn.click()
            await page.wait_for_timeout(1200)
            cam_path = 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/dashboard_camera_tab.png'
            await page.screenshot(path=cam_path, full_page=True)
            print(f"Captured Camera Tab -> {cam_path}")
        else:
            print("Button #btn-tab-camera not found! Current page URL:", page.url)
            
        await browser.close()

if __name__ == "__main__":
    asyncio.run(capture())
