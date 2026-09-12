cd build
cmake .. -G Ninja -DBUILD_TARGET="$1"
ninja