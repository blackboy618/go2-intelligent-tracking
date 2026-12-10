# Behavior supervisor state for intelligent target tracking and following.
std_msgs/Header header

uint8 STATE_IDLE=0
uint8 STATE_TRACKING=1
uint8 STATE_OCCLUDED_PREDICT=2
uint8 STATE_SEARCHING=3
uint8 STATE_PAUSED=4
uint8 STATE_ESTOP=5
uint8 STATE_FAULT=6
uint8 STATE_PARKED=7
uint8 state

string state_name
int32 locked_target_id
string target_class
float32 target_distance
float32 target_bearing
float32 state_elapsed_sec
string status_reason
