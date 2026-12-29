-- run by live.py on open twice: a new Google Chrome window on google.com, even if chrome already has windows open
-- uses chrome's own --new-window flag: telling chrome to make a window and then setting the "front window"'s address
-- changed a tab in an already open window instead. also starts chrome if it isnt running
do shell script "open -na 'Google Chrome' --args --new-window 'https://www.google.com'"
