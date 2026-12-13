# pecka-tvmc-qualification-mission
ROS 2 Humble state-machine qualification run for pecka_tvmc: dive, surge, turn 180 deg CW, surge back, hold depth.

Setup: `pip install python-statemachine`. Put `script.py` in `pecka_tvmc/scripts/`, add it to `install(PROGRAMS ...)` in CMakeLists.txt, then:

    ros2 run pecka_tvmc script.py --ros-args -p depth:=0.8 -p surge_speed:=40

All settings are the `Cfg` and `PID_DEFAULTS` fields at the top of the script, and also ROS parameters.
