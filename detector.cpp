  #include"detector.h"
  #include <chrono>
  // #include "cnn.h"

  //#include <tensorflow/c/c_api.h>

  //  #define lib_detector
  #define onnx
  // #define cascade_detector
  // #define dilib
 

  #define debug_msg
  using namespace std::chrono;
  using namespace std;
  using namespace cv;
  using namespace dlib;


detector::detector(std::string model_name, std::string ip_name, std::string op_name, int inp_size, int channel_size, bool face_tracking, int face_track_freq)
  {

  #ifdef debug_msg
  cout << "DETECTOR CONSTRUCTOR DEBUG 1" << endl;
  cout << "model_name: " << model_name << " ip_name " << ip_name << " op_name: " << op_name << endl;
  #endif

// #ifdef console 
//   cout<<"this is error0000000000000"<< endl;
//   exit();

// #endif 


#ifdef onnx
    env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "landmark_detector");

    session =  new Ort::Session(*env, "data/TNN_112_v3_CelebA (1).onnx", session_options);
    
    std::unique_ptr<char, Ort::detail::AllocatedFree> input_name_allocated = session->GetInputNameAllocated(0, allocator);
    this->input_name = input_name_allocated.get();
    // input_name = session->GetInputNameAllocated(0, allocator).get();

    
    std::unique_ptr<char, Ort::detail::AllocatedFree> output_name_allocated = session->GetOutputNameAllocated(0, allocator);
    this->output_name = output_name_allocated.get();
    cout<<"this is onnnx enter "<<endl;
    // output_name = session->GetOutputNameAllocated(0, allocator).get();
#endif
   
#ifdef dilib
 deserialize(model_name) >> sp;
//  face_cascade.load("haarcascade_frontalface_alt.xml");
//  
 


// 
#endif 


  cout << "b4 cnn" << endl;
  // cnn = new Cnn(model_name.c_str(), ip_name.c_str(),op_name.c_str());
  cout << "aftr cnn" << endl;

  face_track = face_tracking;
  face_track_count = face_track_freq;
  input_size = inp_size;
  channels = channel_size;



#ifdef cascade_detector
  cout << "b4 cnn" << endl;
  cnn = new Cnn(model_name.c_str(), ip_name.c_str(),op_name.c_str());
  cout << "aftr cnn" << endl;


 
  input_shape[0] = 1;
  input_shape[1] = inp_size;
  input_shape[2] = inp_size;
  input_shape[3] = channels;

    
  dims = sizeof(input_shape) / sizeof(input_shape[0]);
 
#endif 

#ifdef cascade_detector
   face_cascade.load("haarcascade_frontalface_alt.xml");
//   cout<<"this is tensorflow model enter "<<endl;
#endif 


    // std::cout << "*****************Input Name: " << input_name << std::endl;
    // std::cout << "Output Name: " << output_name << std::endl;

  #ifdef debug_msg
  cout << "DETECTOR CONSTRUCTOR DEBUG 2" << endl;
  #endif
  }

#ifdef onnx
void detector::get_landmark_crop_onnx(cv::Mat crop_img, cv::Mat& shape)
{

    shape = Mat::zeros(106,2, CV_32FC1);
  
    this->input_name = "input_4";
    this->output_name = "dense_3";

     cout<<"*******************INIT************************"<<endl;
    std::cout << "Input Name: " << input_name << std::endl;
    std::cout << "Output Name: " << output_name << std::endl;
    // exit(1); 

    cv::Mat img_resized;
    cv::resize(crop_img, img_resized, cv::Size(112, 112));

    // Normalize the image (scale pixel values to [0, 1] range)
    img_resized.convertTo(img_resized, CV_32F);
    cout<<"------------------img_resized  "<<img_resized.type()<<"    "<<img_resized.size()<<"    "<<mean(img_resized)<<endl;


    // Prepare the input tensor (convert HWC to NHWC, batch size of 1)
    std::vector<int64_t> input_shape = {1, 112, 112, 3};  // NHWC format
    std::vector<float> input_tensor_values;
    input_tensor_values.assign((float*)img_resized.datastart, (float*)img_resized.dataend);

    // Create an ONNX tensor from the image
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_tensor_values.data(), input_tensor_values.size(), input_shape.data(), input_shape.size());
    
    //Run the model and get the output
    std::vector<const char*> output_names = {output_name};

    cout<<"b4"<<endl;
    cout<<"input_name "<<input_name<<"    "<< output_name<<endl;
    // for(int i = 0; i < output_names.size(); i++){
    //   cout<<*output_names[i]<<endl;
    // }

  
    auto output_tensors = session->Run(Ort::RunOptions{nullptr}, &input_name, &input_tensor, 1, output_names.data(), 1);
    cout<<"after"<<endl;

    // Get the landmarks from the output
    float* output_data = output_tensors[0].GetTensorMutableData<float>();
    cout<<"after1"<<endl; // cv::imshow("Landmarks", crop_img);
    // cv::waitKey(0);
    // cv::destroyAllWindows();


    std::vector<float> landmarks(output_data, output_data + 106 * 2);

    cout<<"after2    "<<shape.size()<<endl;

    // Scale the landmarks back to the original image size
    for (int i = 0; i < 106; i++) {
        shape.at<float>(i,0) = landmarks[2 * i] * crop_img.cols;  // x coordinate
        shape.at<float>(i,1) = landmarks[2 * i + 1] * crop_img.rows;  // y coordinate
    }

      // for (int i = 0; i < 106; i++) {
      //     landmarks[2 * i] *= crop_img.cols;  // x coordinate
      //     landmarks[2 * i + 1] *= crop_img.rows;  // y coordinate

      //     cout<<" i "<<i<<"  "<<landmarks[2 * i] <<"  "
      // }

      // // Draw the landmarks on the original image
      // for (int i = 0; i < 106; i++) {
      //     int x = static_cast<int>(landmarks[2 * i]);
      //     int y = static_cast<int>(landmarks[2 * i + 1]);
      //     cv::circle(crop_img, cv::Point(x, y), 1, cv::Scalar(0, 255, 0), -1);  // Draw small circle at each landmark
      // }

    // shape.convertTo(shape, CV_32FC1, float(input_size));
	  // shape.col(0) = shape.col(0)*crop_img.cols;
	  // shape.col(1) = shape.col(1)*crop_img.rows;
    // Draw the landmarks on the original image
    for (int i = 0; i < 106; i++) {
        // int x = static_cast<int>(landmarks[2 * i]);
        // int y = static_cast<int>(landmarks[2 * i + 1]);
        cv::circle(crop_img, cv::Point(shape.at<float>(i,0), shape.at<float>(i,1)), 5, cv::Scalar(0, 255, 0), -1);  // Draw small circle at each landmark
    }

    // Show the image with landmarks
    // cv::imshow("Landmarks", crop_img);
    // cv::waitKey(0);
    // cv::destroyAllWindows();

    // // Save the output image
    // cv::imshow("ot.jpg", crop_img);
    // exit(1);

    // return 0;
  

}

#endif


  cv::Rect detector::minmax_tracking(Mat shape, int width, int height)
  {
  float x, y, w, h, scale = 0.08, x2, y2;
  cv::Rect face;
  double min_val, max_val;
  minMaxLoc(shape.col(0), &min_val, &max_val);
  x = float(min_val);
  x2 = float(max_val);
  w = max_val - min_val;
  minMaxLoc(shape.col(1), &min_val, &max_val);
  y = float(min_val);
  y2 = float(max_val);
  h = max_val - min_val;
  face.x = max(0, int(x - (w * scale)));
  face.y = max(0, int(y - (h * scale)));
  face.width = int(min(width, int(x2 + (w * scale)))) - face.x;
  face.height = int(min(height, int(y2 + (h * scale)))) - face.y;

  return face;
  }

  void detector::make_face_square(cv::Rect& face_rect, int width, int height)
  {
  face_rect.x = face_rect.x > 0 ? face_rect.x : 0;
  face_rect.y = face_rect.y > 0 ? face_rect.y : 0;
  face_rect.width = face_rect.x + face_rect.width < width ? face_rect.width : width - face_rect.x;
  face_rect.height = face_rect.y + face_rect.height < height ? face_rect.height : height - face_rect.y;
  face_rect = make_bbox_square(face_rect);
  return;
  }

  void detector::face_crop(cv::Rect& face_rect, cv::Mat img, cv::Mat& crop_img)
  {

  crop_img = Mat::zeros(cv::Size(face_rect.width, face_rect.height), CV_8UC3);
  int pre_face_x = face_rect.x;
  int pre_face_y = face_rect.y;


  face_rect.width = face_rect.x > -1 ? face_rect.width : face_rect.width + face_rect.x;
  face_rect.height = face_rect.y > -1 ? face_rect.height : face_rect.height + face_rect.y;

  face_rect.x = face_rect.x > 0 ? face_rect.x : 0;

  face_rect.y = face_rect.y > 0 ? face_rect.y : 0;



  face_rect.width = face_rect.x + face_rect.width < img.cols ? face_rect.width : img.cols - face_rect.x;
  face_rect.height = face_rect.y + face_rect.height < img.rows ? face_rect.height : img.rows - face_rect.y;

  cv::Rect crop_rect;
  crop_rect.x = abs(face_rect.x - pre_face_x);
  crop_rect.y = abs(face_rect.y - pre_face_y);
  crop_rect.width = face_rect.width;
  crop_rect.height = face_rect.height;


  img(face_rect).copyTo(crop_img(crop_rect));

  // imshow("crop_img", crop_img);
  // waitKey(0);

  return;
  }


  void detector::get_face_rect(cv::Mat image, std::vector<cv::Rect>& faces_cv)
  {

  cout << "**************************************running detector" << endl;
 
  cv::Mat temp_img = image.clone();
  float sc = 2.5;


  if (image.rows > 480 || image.cols > 480)
  {
  sc = image.cols / 480.0;
  cv::resize(image, temp_img, Size(image.cols / sc, image.rows / sc));
  }
  cout << "image  " << image.size() << endl;

  
  //cv::resize(image, temp_img, Size(image.cols / sc, image.rows / sc));



  cout << "a1" << endl;
  cout << "temp_img " << temp_img.size() << temp_img.type() << endl;
  
  dlib::cv_image<dlib::bgr_pixel> cimg(temp_img);
  cout << "a2" << endl;

  std::vector<dlib::rectangle> faces = dlib_detector(cimg);

  // cout << "faces  " << faces.size() << endl;



  if (faces.size() > 0) {

  cv::Rect temp_rect;
  int rows = temp_img.rows;
  int cols = temp_img.cols;
  for (int i = 0; i < faces.size(); ++i)
  {
  if (image.rows > 480 || image.cols > 480)
  {

  temp_rect.x = faces[i].left() * sc;
  temp_rect.y = faces[i].top() * sc;

  temp_rect.width = (faces[i].right() - faces[i].left()) * sc;
  temp_rect.height = (faces[i].bottom() - faces[i].top()) * sc;
  }
  else
  {
  temp_rect.x = faces[i].left();
  temp_rect.y = faces[i].top();
  temp_rect.width = (faces[i].right() - faces[i].left());
  temp_rect.height = (faces[i].bottom() - faces[i].top());

  }


  faces_cv.push_back(temp_rect);
  }

  }
  else {
  // cout<<"face nt detected"<<endl;
  }
  
 #ifdef cascade_detector

  cv::Mat gray;
  // cvtColor(image, gray, CV_BGR2GRAY);
  // cout<<"gray: "<<gray.type()<<"  "<<gray.size()<<endl;
  // imshow("img", gray);
  // waitKey(0);scale
  face_cascade.detectMultiScale(gray, faces_cv);
  cout<<"faces: "<<faces_cv.size()<<endl;
  #endif

  cout << "exiting detector" << endl;
  return;
  }


   void detector::get_landmark_crop(cv::Mat crop_img, cv::Mat& landmarks)
   {
    // void* result_buff;
  #ifdef dilib
  landmarks = Mat::zeros(68,2, CV_32F); // Creating a cv::Mat of size [num_parts, 2]

  crop_img.convertTo(crop_img, CV_8UC3);

  cv_image<bgr_pixel> dlib_img(crop_img);
  dlib::rectangle face(0, 0, crop_img.cols, crop_img.rows);
  full_object_detection shape = sp(dlib_img, face);

  float scale_x = crop_img.rows / float(input_size);
  float scale_y = crop_img.cols / float(input_size);

  for (int i = 0; i < shape.num_parts(); ++i) {
  landmarks.at<float>(i, 0) = shape.part(i).x();  // x-coordinate
  landmarks.at<float>(i, 1) = shape.part(i).y();  // y-coordinate
  }

#endif

    // shape = Mat(Size(2, 106), CV_32FC1, static_cast<float*>(result_buff));
  landmarks.convertTo(landmarks, CV_32FC1);
//  #endif // landmarks.col(0) = landmarks.col(0).mul(scale_x);
 
 
 #ifdef cascade_detector // landmarks.col(1) = landmarks.col(1).mul(scale_y);
void* result_buff;

  crop_img.convertTo(crop_img, CV_32FC3, 1.0 / 255.0);
	 float  scale_x = crop_img.rows / float(input_size);
	 float  scale_y = crop_img.cols / float(input_size);
	cout << "float -> " << scale_x << "  " << scale_y <<endl;
	cv::resize(crop_img, crop_img, cv::Size(input_size, input_size));


	result_buff = cnn->Run(crop_img.data, input_shape, dims);
	cout <<result_buff;
  // cout<<"3"<<endl;

	landmarks = cv::Mat(cv::Size(2, 106), CV_32FC1, static_cast<float*>(result_buff));
	landmarks.convertTo(landmarks, CV_32FC1, float(input_size));
	landmarks.col(0) = landmarks.col(0).mul(scale_x);
	landmarks.col(1) = landmarks.col(1).mul(scale_y);
	// imshow("shape", shape);
  cout<<"444444444444444444444444444444444444"<<endl;

#endif

    return;
   }





#ifdef onnx
  int detector::get_face_landmark(cv::Mat image, cv::Mat& shape)
  {


// cout<<"this"<<this->input_name<<endl;
// exit(1);
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 1" << endl;
  cout << "image: " << image.size() << " shape: " << shape.size() << endl;
  #endif

  std::vector<cv::Rect> faces_cv;
  cv::Rect face;
  Mat crop_img;
  int num_face;
  if (face_track && counter_face_track > 0 && (counter_face_track < face_track_count || face_track_count == -1))
  {

  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 2" << endl;
  cout << "face_track: " << face_track << " counter_face_track: " << counter_face_track << " face_track_count: " << face_track_count << endl;
  #endif
  //determine whether its first frame, reset after count

  //face = get_enclosing_bbox(pre_shape, 5, 27);
  face = minmax_tracking(pre_shape, image.cols, image.rows);

  face = make_bbox_square(face);


  if (face.x >= 0 && face.y >= 0 && face.x + face.width < image.cols && face.y + face.height < image.rows)
  {
  // if (face.x >= -face.width/4 && face.y >= -face.height/4 && face.x + face.width < image.cols+ face.width/4 && face.y + face.height < image.rows+ face.height/4)
  // {
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 3" << endl;
  cout << "face: " << face << endl;
  #endif
  // cv::remake_bbox_squarectangle(image, face, 255, 1);
  // waitKey(0);
  // imshow("rect", image);
  crop_img = image(face);
  crop_img.convertTo(crop_img, CV_32FC3, 1.0 / 255.0);
  get_landmark_crop(crop_img, shape);
  shape.col(0) += face.x;
  shape.col(1) += face.y;
  ++counter_face_track;
  float temp_1 = float(sum(abs(pre_shape.col(0) - shape.col(0)))[0]) / float(face.width);
  float temp_2 = float(sum(abs(pre_shape.col(1) - shape.col(1)))[0]) / float(face.height);
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 4" << endl;
  cout << "temp_1: " << temp_1 << " temp_2: " << temp_2 << endl;
  #endif
  if (temp_1 > 10.0 || temp_2 > 10.0)
  {
  counter_face_track = 0;
  return get_face_landmark(image, shape);
  }
  face_rect = face;
  }
  else
  {
  counter_face_track = 0;
  return get_face_landmark(image, shape);
  }
  tracking_status = 1;


  }
  else
  {
  tracking_status = 0;
  // Rect track_face_rect =Rect(-1,-1,-1,-1);
  // if (counter_face_track>=0)//>=0 mean track rect iou will work also in case of detection only. ==0 mean only fopr tracking.
  // {
  // track_face_rect = get_enclosing_bbox(pre_shape, 5, 27);
  // //track_face_rect = make_bbox_square(track_face_rect);
  // make_face_square(track_face_rect, image.cols, image.rows );
  //
  //
  //
  // }
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 5" << endl;
  cout << "faces_cv: " << faces_cv.size() << endl;
  #endif

  get_face_rect(image, faces_cv);

  num_face = faces_cv.size();

  if (num_face >= 1)
  {
  face = faces_cv[0];
  // cv::rectangle(image, face, 255, 1);

  if (face.x >= 2 && face.y >= 2 && face.x + face.width < image.cols - 2 && face.y + face.height < image.rows - 2)
  {
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 6" << endl;
  cout << "face: " << face << endl;
  #endif
  counter_face_track = 1;
  }
  else
  {
  counter_face_track = 0;
  }
  }
  else
  {
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 7" << endl;
  cout << "no face*************************************" << endl;
  #endif

  face_rect = cv::Rect(-1, -1, -1, -1);
  counter_face_track = -1;
  return 0;
  }


  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 8" << endl;
  cout << "face_rect: " << face.x << " " << face.y << " " << face.width << "  " << face.height << endl;
  cout << "image: " << image.cols << "  " << image.rows << endl;
  #endif
  if (check_bounds_exceeds(face, image.cols, image.rows))
  {
  make_face_square(face, image.cols, image.rows);
  crop_img = image(face);
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 9" << endl;
  cout << "both side exceeeds" << endl;
  //return 0;
  #endif
  }
  else
  {
  face_crop(face, image, crop_img);
  #ifdef debug_msg
  cout << "GET FACE LANDMARK DEBUG 10" << endl;
  cout << "single side exceeeds" << endl;
  cout << "crop_img: " << crop_img.size() << endl;
  //return 0;
  #endif
  }



  crop_img.convertTo(crop_img, CV_32FC3, 1.0 / 255.0);
 
#ifdef onnx
  get_landmark_crop_onnx(crop_img, shape);
#endif


  //  get_landmark_crop(crop_img,shape );


  shape.col(0) += face.x;
  shape.col(1) += face.y;
  
  face_rect = face;
  
  }
  shape.copyTo(pre_shape);

  return 1;
  }
  #endif


  cv::Rect detector::get_enclosing_bbox(cv::Mat landmarks, int left_ct, int right_ct)
  {
  auto num_landmarks = landmarks.cols / 2;
  double min_x_val, max_x_val, min_y_val, max_y_val;
  cv::minMaxLoc(landmarks.col(0), &min_x_val, &max_x_val);
  cv::minMaxLoc(landmarks.col(1), &min_y_val, &max_y_val);

  int width = int(max_x_val - min_x_val);
  int height = int(max_y_val - min_y_val);

  int m_face_center_x = float(mean(landmarks.col(0))[0]);
  int m_face_center_y = float(mean(landmarks.col(1))[0]);

  Mat contour;
  landmarks.rowRange(0, 17).copyTo(contour);
  int face_center_x = ((landmarks.at<float>(left_ct, 0) + landmarks.at<float>(right_ct, 0)) / 2.0);/// + m_)*0.5;
  int face_center_y = ((landmarks.at<float>(left_ct, 1) + landmarks.at<float>(right_ct, 1)) / 2.0);/// + float(mean(contour.col(1))[0]))*0.5;

  face_center_x = int(face_center_x * 0.5 + m_face_center_x * 0.5);
  face_center_y = int(face_center_y * 0.5 + m_face_center_y * 0.5);

  min_x_val = (face_center_x - (width / 2.0));
  min_y_val = (face_center_y - (height / 2.0));


  return cv::Rect(min_x_val, min_y_val, width, height);
  };

  cv::Rect detector::make_bbox_square(cv::Rect bounding_box)
  {
  auto center_x = bounding_box.x + bounding_box.width / 2.0;
  auto center_y = bounding_box.y + bounding_box.height / 2.0;
  auto box_size = std::min(bounding_box.width, bounding_box.height);
  return cv::Rect(center_x - box_size / 2.0, center_y - box_size / 2.0, box_size, box_size);
  };




  cv::Rect detector::get_face_rect()
  {
  return face_rect;
  }

  bool detector::get_tracking_status()
  {
  return tracking_status;
  }

  int detector::union_area(cv::Rect r1, cv::Rect r2, int area_intersection)
  {
  int area_union = (r1.width * r1.height) + (r2.width * r2.height) - area_intersection;
  return area_union;
  }

  int detector::intersection_area(cv::Rect r1, cv::Rect r2)
  {
  int x = max(r1.x, r2.x);
  int y = max(r1.y, r2.y);
  int w = min(r1.x + r1.width, r2.x + r2.width) - x;
  int h = min(r1.y + r1.height, r1.y + r2.height) - y;
  if (w < 0 || h < 0)
  {
  return 0;
  }
  return w * h;
  }

  float detector::iou(cv::Rect r1, cv::Rect r2)
  {
  if (r1.x > r1.x + r1.width || r1.y > r1.y + r1.height || r2.x > r2.x + r2.width || r2.y > r2.y + r2.height)
  {
  return 0.0;
  }
  float area_i = intersection_area(r1, r2);
  float area_u = union_area(r1, r2, area_i);

  return area_i / float(area_u + 1e-6);
  }

  bool detector::check_bounds_exceeds(cv::Rect face_rect, int width, int height)
  {
  int x_bounds = 0, y_bounds = 0;
  if (face_rect.x < 0)
  ++x_bounds;
  if (face_rect.x + face_rect.width > width)
  ++x_bounds;
  if (face_rect.y < 0)
  ++y_bounds;
  if (face_rect.y + face_rect.height > height)
  ++y_bounds;
  if (y_bounds > 1 || x_bounds > 1)
  return 1;
  return 0;


  }
