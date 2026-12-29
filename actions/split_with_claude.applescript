-- run by live.py on double click 2 fingers: the app in front goes on the left half of the screen, Claude on the right half
-- side by side windows, not macOS split view: macOS 14 has no shortcut or script command for real split view
-- full screen apps get taken out of full screen first. needs accessibility permission for vs code / terminal
-- to try it without a gesture: osascript actions/split_with_claude.applescript
use framework "AppKit"
use scripting additions

-- usable screen area (no menu bar, no dock), in the top-left coordinates windows use. cocoa counts y from the bottom
set scr to current application's NSScreen's mainScreen()
set fullFrame to scr's frame()
set visFrame to scr's visibleFrame()
set W to item 1 of item 2 of visFrame
set H to item 2 of item 2 of visFrame
set X to item 1 of item 1 of visFrame
set Y to (item 2 of item 2 of fullFrame) - (item 2 of item 1 of visFrame) - H
set half to W div 2

tell application "System Events" to set frontName to name of first application process whose frontmost is true
if frontName is in {"Claude", "Python", "python3"} then return -- Claude itself, or the camera window: nothing to pair with

my place(frontName, X, Y, half, H)

-- Claude gets moved in the background without switching to it, then raised, so you only see the finished split.
-- only if its window is closed (or Claude isnt running) does it have to be opened visibly first
tell application "System Events" to set hasWindow to (exists application process "Claude") and ((count of windows of application process "Claude") > 0)
if not hasWindow then
	tell application "Claude" to reopen -- like clicking its dock icon: opens a window (activate alone doesnt)
	repeat 100 times -- up to 5s, longer if Claude wasnt running
		tell application "System Events" to if (count of windows of application process "Claude") > 0 then exit repeat
		delay 0.05
	end repeat
end if
my place("Claude", X + half, Y, W - half, H)
set claudeWin to my mainWindow("Claude")
if claudeWin is not missing value then tell application "System Events" to perform action "AXRaise" of claudeWin -- in front, but you stay in your app
if not hasWindow then tell application "System Events" to set frontmost of application process frontName to true -- reopen switched to Claude, go back

on mainWindow(appName)
	-- the main window, not window 1: a full screen app also has an invisible strip window along the top (1512x37 for vs code)
	tell application "System Events" to tell application process appName
		repeat with w in windows
			try
				if value of attribute "AXMain" of w then return contents of w
			end try
		end repeat
	end tell
	return missing value
end mainWindow

on place(appName, x, y, w, h)
	set win to my mainWindow(appName)
	if win is missing value then return
	tell application "System Events"
		try
			set fs to value of attribute "AXFullScreen" of win
		on error
			set fs to false
		end try
		if fs then set value of attribute "AXFullScreen" of win to false
	end tell
	if fs then -- wait for it to be out of full screen, checking every 50 ms instead of a fixed 1.2 s
		repeat 60 times
			delay 0.05
			-- look it up again each time: leaving full screen removes the strip window, so old window numbers point at nothing
			set win to my mainWindow(appName)
			if win is not missing value then
				tell application "System Events" to if not (value of attribute "AXFullScreen" of win) then exit repeat
			end if
		end repeat
	end if
	-- move it, then check it stayed: right after leaving full screen the animation can still put it back
	repeat 40 times
		set win to my mainWindow(appName)
		if win is not missing value then
			tell application "System Events"
				set position of win to {x, y}
				set size of win to {w, h}
				set p to position of win
			end tell
			if (item 1 of p) - x < 2 and x - (item 1 of p) < 2 and (item 2 of p) - y < 2 and y - (item 2 of p) < 2 then exit repeat
		end if
		delay 0.05
	end repeat
end place
