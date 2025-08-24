#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/objdetect.hpp>  // for cascade classifier 
#include <iostream>
#include <vector>
#include <string>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/dnn.h>
#include <dlib/opencv.h>

using namespace cv;
using namespace std;

///dlib
// Function to draw landmarks from XML file
void draw_landmarks_from_xml(Mat& img, const cv::Mat& shape, const vector<int>& bbox, float scale_x, float scale_y)
{
    for (int i = 0; i < shape.rows; i++) {
        float x = shape.at<float>(i, 0) * scale_x;
        float y = shape.at<float>(i, 1) * scale_y;
        cv::circle(img, cv::Point(static_cast<int>(x), static_cast<int>(y)), 2, Scalar(0, 0, 255), -1);  // Red color for XML landmarks
    }
}

void detect_faces(Mat& img)
{
    CascadeClassifier face_cascade;
    face_cascade.load("/home/rahul/pushkar/Demo/haarcascade_frontalface_default.xml");

    if(face_cascade.empty()) {
        cout << "Classifier has not been loaded!\n";
        return;
    }

    vector<Rect> faces;
    face_cascade.detectMultiScale(img, faces, 1.1, 10);
    
    if (faces.empty()) {
        cout << "No faces detected!" << endl;
        return;
    }

    Mat src_face = img(faces[0]);

    // Draw bounding box around detected face
    rectangle(img, faces[0], Scalar(255, 0, 0), 2);

    dlib::cv_image<dlib::bgr_pixel> face_src_dlib(src_face);

    // Load the Dlib shape predictor
    dlib::shape_predictor shape;
    dlib::deserialize("/home/rahul/pushkar/Demo/shape_predictor_68_face_landmarks.dat") >> shape;

    // Get the face landmarks using Dlib
    auto landmarks_src = shape(face_src_dlib, dlib::rectangle(0, 0, face_src_dlib.nc() - 1, face_src_dlib.nr() - 1));

    // Draw the landmarks on the face (Dlib detected landmarks)
    for (unsigned int i = 0; i < 68; ++i) {
        int x = landmarks_src.part(i).x() + faces[0].x;
        int y = landmarks_src.part(i).y() + faces[0].y;
        circle(img, Point(x, y), 2, Scalar(0, 255, 0), -1);  // Green color for Dlib landmarks
    }

    // Now read the XML file for additional landmarks
    cv::FileStorage fs("/path_to_xml_file.xml", cv::FileStorage::READ);
    if (!fs.isOpened()) {
        std::cerr << "Failed to open XML file!" << std::endl;
        return;
    }

    // Read the shape matrix (68 points with x and y coordinates) and bounding box from XML
    cv::Mat shape_xml;
    vector<int> bbox;
    fs["shape"] >> shape_xml;
    fs["bBox"] >> bbox;

    // Scaling the XML landmarks to match the image size
    float scale_x = static_cast<float>(img.cols) / bbox[2];
    float scale_y = static_cast<float>(img.rows) / bbox[3];

    // Draw the landmarks from XML
    draw_landmarks_from_xml(img, shape_xml, bbox, scale_x, scale_y);

    fs.release();  // Close the XML file
}

int main()
{
    string path = "/home/rahul/pushkar/Demo/images/1.jpg";
    Mat img = imread(path);
    if (img.empty()) {
        cout << "Failed to load image!" << endl;
        return -1;
    }

    detect_faces(img);

    imshow("Face Detection", img);
    waitKey(0);

    return 0;
}


///onnnx


#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include "detector.h"
#include <vector>


using namespace cv;
using namespace std;




int main(){
    // Load the image
    Mat img = imread("test_images/model3.jpeg");
    if (img.empty()) {
        cerr << "Error: Could not load image." << endl;
        return -1;
    }

    std::vector<cv::Rect> faces_cv;       
    // // Create an instance of the detector class
    detector fd_obj("data/TNN_112_v3_CelebA (1).onnx", "input_1", "flatten/Reshape", 112, 3, true, 10);
    
     fd_obj.get_face_rect(img, faces_cv);
     Mat image;
   

    // Check if any faces were detected
    if (faces_cv.empty()) {
        cerr << "No faces detected." << endl;
        return -1;
    }


  
    Mat detected_image = img(faces_cv[0]);
   
	

    int a = faces_cv[0].x;
    int b = faces_cv[0].y;
  
	
    
    // Get the landmarks for the detected face
    Mat new_shape(68, 2, CV_32FC1);
	// Mat new_shape;

    
    
    fd_obj.get_face_landmark(detected_image, new_shape);

    for (int i = 0; i < new_shape.rows; i++) {
        new_shape.at<float>(i, 0) += a;  // Adjust x coordinate
        new_shape.at<float>(i, 1) += b;  // Adjust y coordinate
    }

    for (int i = 0; i< new_shape.rows; i++)
    {
        circle(img, cv::Point(new_shape.at<float>(i, 0), new_shape.at<float>(i, 1)), 2, Scalar(255, 255, 255), 1);
         cv::putText(img, to_string(i), cv::Point(new_shape.at<float>(i,0), new_shape.at<float>(i,1)) ,1,1 ,Scalar(255,0,255));
    }

    
    imshow("Landmarks on Face", img);
    waitKey(0);

    return 0;
}







