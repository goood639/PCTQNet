#!/bin/bash
set -e
cd "$(dirname "$0")"



sh scripts/PCTQNet/etth1.sh;
sh scripts/PCTQNet/etth2.sh;
sh scripts/PCTQNet/ettm1.sh;
sh scripts/PCTQNet/ettm2.sh;
sh scripts/PCTQNet/weather.sh;
sh scripts/PCTQNet/electricity.sh;
sh scripts/PCTQNet/traffic.sh;
sh scripts/PCTQNet/solar.sh;
sh scripts/PCTQNet/pems03.sh;
sh scripts/PCTQNet/pems04.sh;
sh scripts/PCTQNet/pems07.sh;
sh scripts/PCTQNet/pems08.sh;
