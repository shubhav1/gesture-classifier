-- run by live.py on point 2 fingers: brings up Spotify in full screen
-- if spotify is already full screen on its own space, this just switches there. starts it if it isnt running
tell application "Spotify"
	reopen -- like clicking its dock icon: opens its window if it was closed
	activate
end tell
repeat 100 times -- up to 5s for its window, longer if spotify wasnt running
	set win to my mainWindow("Spotify")
	if win is not missing value then exit repeat
	delay 0.05
end repeat
if win is missing value then return
tell application "System Events"
	try
		if not (value of attribute "AXFullScreen" of win) then set value of attribute "AXFullScreen" of win to true
	end try
end tell

on mainWindow(appName)
	-- the main window, not window 1: a full screen app also has an invisible strip window along the top
	tell application "System Events"
		if not (exists application process appName) then return missing value
		tell application process appName
			repeat with w in windows
				try
					if value of attribute "AXMain" of w then return contents of w
				end try
			end repeat
		end tell
	end tell
	return missing value
end mainWindow
