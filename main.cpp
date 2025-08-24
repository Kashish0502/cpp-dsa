#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
#include <dlib/opencv.h>
#include <dlib/image_processing.h>

#include <opencv2/objdetect.hpp>  // Add this for face detection



using namespace cv;
using namespace std;

// Function to save landmarks to XML
void save_landmarks_to_xml(const std::string& filename, const cv::Mat& shape ) {
   
    cv::FileStorage fs(filename, cv::FileStorage::WRITE);
    fs << "shape" << shape;
    fs.release();  
    cout << "Landmarks saved to " << filename << endl;
}

// Function to draw landmarks
void draw_landmarks(Mat& img, const cv::Mat& shape) {
    for (int i = 0; i < shape.rows; i++) {
        float x = shape.at<float>(i, 0);
        float y = shape.at<float>(i, 1);
        cv::circle(img, cv::Point(static_cast<int>(x), static_cast<int>(y)), 2, Scalar(0, 255, 0), -1);  // Green color for landmarks
    }
}

// Function to detect faces and landmarks
cv::Mat detect_faces(Mat& img) {
    // Load Haar cascade for face detection
    CascadeClassifier face_cascade;
    if (!face_cascade.load("haarcascade_frontalface_alt.xml")) {
        cout << "Classifier has not been loaded!\n";
        return Mat();
    }

    vector<Rect> faces;
    face_cascade.detectMultiScale(img, faces, 1.1, 10);
    
    if (faces.empty()) {
        cout << "No faces detected!" << endl;
        return Mat();
    }

    // Extract the first detected face
    Mat src_face = img(faces[0]);

    // Convert OpenCV image to Dlib format
    dlib::cv_image<dlib::bgr_pixel> face_src_dlib(src_face);

    // Load Dlib's shape predictor (68 landmark model)
    dlib::shape_predictor shape_predictor;
    dlib::deserialize("shape_predictor_68_face_landmarks.dat") >> shape_predictor;
   
    // Detect facial landmarks
    auto landmarks_src = shape_predictor(face_src_dlib, dlib::rectangle(0, 0, face_src_dlib.nc() - 1, face_src_dlib.nr() - 1));

    // Convert Dlib landmarks to OpenCV Mat
    cv::Mat shape(68, 2, CV_32F);
    for (unsigned int i = 0; i < 68; ++i) {
        shape.at<float>(i, 0) = landmarks_src.part(i).x() + faces[0].x;  // Adjust for full image coordinates
        shape.at<float>(i, 1) = landmarks_src.part(i).y() + faces[0].y;
    }

    // Draw landmarks
    draw_landmarks(img, shape);

    return shape; // Return the landmarks as a matrix
}

int main() {
    string path = "/home/kashish/test_images/12.jpg";
    Mat img = imread(path);
    if (img.empty()) {
        cout << "Failed to load image!" << endl;
        return -1;
    }

    // Detect face and landmarks
    cv::Mat landmarks = detect_faces(img);
    
      landmarks.col(0) /= float(img.cols);
  landmarks.col(1) /= float(img.rows);
  cout<<"ladnmark "<< landmarks<<endl;
  


    if (!landmarks.empty()) {
        save_landmarks_to_xml("68_landmarks.xml", landmarks);
    }

    imshow("Face Detection", img);
    waitKey(0);

    return 0;
}
