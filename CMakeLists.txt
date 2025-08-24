cmake_minimum_required(VERSION 3.0)

project( build )

set(CMAKE_CXX_FLAGS "-std=c++14")
set(CMAKE_CXX_FLAGS "-O3" )

# add_executable( build  main.cpp detector.cpp cnn.cpp ) # use for build local testing
add_executable( build  practice.cpp ) # use for build local testing


#include_directories("/home/rushali/library/opencv_4.5/include/opencv4")
include_directories("/home/kashish/dependencies/library/opencv4/include")
include_directories("/home/kashish/dependencies/library/new_library/prebuilt/inc")
include_directories("/home/kashish/dependencies/library/new_library/libtensorflow-cpu/include")
include_directories("/home/kashish/dependencies/library/new_library/dlib/include/")
include_directories("/home/kashish/dependencies/onnxruntime-linux/onnxruntime-linux-x64/include")



#file(GLOB OpenCV_LIBS "/home/rushali/library/opencv_4.5/libs/*.so");
file(GLOB OpenCV_LIBS "/home/kashish/dependencies/library/opencv4/lib/*.so")
file(GLOB VNN_LIBS "/home/kashish/dependencies/library/new_library/prebuilt/lib/*.so" )
file(GLOB DLIB_LIBS "/home/kashish/dependencies/library/new_library/dlib/libs/*.so")
file(GLOB DLIB_LIBS "/home/kashish/dependencies/library/new_library/dlib/libs/*.so")
file(GLOB TF_LIBS "/home/kashish/dependencies/library/new_library/libtensorflow-cpu/libs/*.so")
file(GLOB OpenCV_LIBS1 "/home/kashish/dependencies/library/new_library/opencv4/lib/libopencv_dnn.so.407")
file(GLOB ORT_LIBS "/home/kashish/dependencies/onnxruntime-linux/onnxruntime-linux-x64/lib/*.so")


target_link_libraries( build ${OpenCV_LIBS} ${VNN_LIBS} ${TF_LIBS} ${DLIB_LIBS} ${OpenCV_LIBS1} ${ORT_LIBS})

#export LD_LIBRARY_PATH=/home/kashish/dependencies/library/new_library/prebuilt/lib:$LD_LIBRARY_PATH
#export LD_LIBRARY_PATH=/home/kashish/dependencies/library/opencv4/lib:$LD_LIBRARY_PATH