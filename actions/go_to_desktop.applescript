-- run by live.py on throw right: jumps to the desktop from any full-screen app (each full-screen app is its own space)
-- presses ctrl + 1 = mission control's "switch to desktop 1". that shortcut is off by default:
-- system settings > keyboard > keyboard shortcuts > mission control > switch to desktop 1
-- sent through System Events: keypresses faked by libraries (pynput, pyautogui) get ignored by mission control
tell application "System Events" to key code 18 using control down
