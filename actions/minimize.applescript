-- run by live.py on throw up: minimizes the window you're in to the dock, like its yellow button
-- full screen windows cant be minimized (the yellow button is off there), so they leave full screen first
-- needs accessibility permission for vs code / terminal

tell application "System Events" to set frontName to name of first application process whose frontmost is true
if frontName is in {"Python", "python3"} then return -- the camera window, keep it up

set win to my mainWindow(frontName)
if win is missing value then return
tell application "System Events"
	try
		set fs to value of attribute "AXFullScreen" of win
	on error
		set fs to false
	end try
	if fs then set value of attribute "AXFullScreen" of win to false
end tell
if fs then -- wait for it to be out of full screen, checking every 50 ms
	repeat 60 times
		delay 0.05
		-- look it up again each time: leaving full screen removes its invisible strip window, so old window numbers point at nothing
		set win to my mainWindow(frontName)
		if win is not missing value then
			tell application "System Events" to if not (value of attribute "AXFullScreen" of win) then exit repeat
		end if
	end repeat
	delay 0.3 -- minimizing mid animation gets ignored
	set win to my mainWindow(frontName)
	if win is missing value then return
end if
tell application "System Events" to set value of attribute "AXMinimized" of win to true

on mainWindow(appName)
	-- the main window, not window 1: a full screen app also has an invisible strip window along the top
	tell application "System Events" to tell application process appName
		repeat with w in windows
			try
				if value of attribute "AXMain" of w then return contents of w
			end try
		end repeat
	end tell
	return missing value
end mainWindow
