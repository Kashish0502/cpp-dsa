#pragma once
#ifndef DETECTOR
#define DETECTOR

#include <dlib/opencv.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/image_processing/render_face_detections.h>
#include <dlib/image_processing.h>
#include <dlib/gui_widgets.h>
#include <opencv2/objdetect.hpp>

#include <onnxruntime_cxx_api.h>

#include<opencv2/opencv.hpp>
#include "cnn.h"
#define onnx

// #define cascade_detector
// #define dilib
 
 
 



class detector
{
public:
    

	detector(std::string model_name, std::string ip_name, std::string op_name, int inp_size = 112, int channel_size = 3, bool face_tracking = 1, int face_track_freq = -1);
	void get_face_rect(cv::Mat image, std::vector<cv::Rect>& faces_cv);

	void get_landmark_crop(cv::Mat crop_img, cv::Mat& shape);

	int get_face_landmark(cv::Mat image, cv::Mat& shape);

	cv::Rect minmax_tracking(cv::Mat shape, int width, int height);
	cv::Rect get_face_rect();
	bool get_tracking_status();
#ifdef onnx
	void get_landmark_crop_onnx(cv::Mat crop_img, cv::Mat& shape);

	const char* input_name;
    const char* output_name;
	Ort::Env *env;
    Ort::SessionOptions session_options;
    Ort::Session *session;
	Ort::AllocatorWithDefaultOptions allocator;
#endif

private:



	bool tracking_status;
	cv::Rect face_rect;

	int input_size;
	int channels;
	bool face_track;
	int face_track_count = -1;
	int counter_face_track = -1;
	int64_t input_shape[4];
	int dims;


	cv::Mat pre_shape;


	dlib::frontal_face_detector dlib_detector = dlib::get_frontal_face_detector();

#ifdef dilib
	dlib::shape_predictor sp;
#endif 
#ifdef cascade_detector
    Cnn* cnn;
	cv::CascadeClassifier face_cascade;

#endif
	

	cv::Rect make_bbox_square(cv::Rect bounding_box);
	cv::Rect get_enclosing_bbox(cv::Mat landmarks, int left_ct = 5, int right_ct = 27);
	int union_area(cv::Rect r1, cv::Rect r2, int area_intersection);
	int intersection_area(cv::Rect r1, cv::Rect r2);
	float iou(cv::Rect r1, cv::Rect r2);
	void face_crop(cv::Rect& face_rect, cv::Mat img, cv::Mat& crop_img);
	void make_face_square(cv::Rect& face_rect, int width, int height);
	bool check_bounds_exceeds(cv::Rect face_rect, int width, int height);
	// void get_landmark_crop_onnx(cv::Mat crop_img, cv::Mat& shape);

};

///---------------------DOCS----------------------///
/*
------to call--------
detector det_obj("D:/orbo/makeup_cv/mbv2_1_022_small.pb","input_1","conv2d/BiasAdd",112, 3, 1,-1);//1 to enable tracking
get_face_landmark(frame, shape);



detector(std::string model_name, std::string ip_name, std::string op_name, bool face_tracking, int face_track_freq=1);
		->first 5 are tensorflow model params, face_tracking -> 1 to run detector after 1 frame each,-1 for complete tracking
		-> face_track_freq >1 it runs detector only after given number,(expects when boundary condition strike).


void get_face_rect(cv::Mat image (image 0-255 ,3 channel), std::vector<cv::Rect>& faces_cv)
		->Give all face rect as cv_rect input is full image & empty face_rect .
		->Resize image as Size(image.cols / 2, image.rows / 2) for detection if (image.rows>480 || image.cols>480)

void get_landmark_crop(cv::Mat crop_img(float image 0-1,3 channel), cv::Mat &shape)
		->give landmark for cropped image.

int get_face_landmark(cv::Mat image(image 0-255,3 channel), cv::Mat& shape);
	-> get face landmark
	->return 0 if no face detected, return 1 is succesfully executed
*/



#endif
