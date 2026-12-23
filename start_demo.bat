@echo off
chcp 65001 >nul
rem 上台用：連板子、啟動 App、開網頁。板子用 USB 接筆電後，點兩下這個檔。
set "ADB=%LOCALAPPDATA%\Arduino15\packages\arduino\tools\adb\32.0.0\adb.exe"

echo [1/3] 找板子（一直停在這裡，就是 USB 沒接好或板子還在開機）
"%ADB%" wait-for-device

echo [2/3] 啟動貪食蛇 App，等網頁打得開
:try
rem App 已經在跑的話，start 會說 is running，不影響；有沒有成功看網頁打不打得開
"%ADB%" shell "arduino-app-cli app start user:snake-duel" >nul 2>&1
"%ADB%" forward tcp:7000 tcp:7000 >nul
curl -s -o nul --max-time 3 http://localhost:7000
if errorlevel 1 (
  echo       還沒好，3 秒後再試
  ping -n 4 127.0.0.1 >nul
  goto try
)

echo [3/3] 打開網頁，按「開始」就會從第 3 局打
start "" http://localhost:7000
