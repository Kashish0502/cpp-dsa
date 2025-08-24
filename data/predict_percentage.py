import sys
import numpy as np
import pickle
import cv2
from sklearn.ensemble import RandomForestRegressor

def mean_info(temp):
    non_zero_px_length = np.count_nonzero(temp)
    sum_px = np.sum(temp)
    
    if(non_zero_px_length==0):
        mean_px = sum_px
    else:
        mean_px = sum_px/non_zero_px_length
    return mean_px

###############################################################################
def main():
    f1=[]
    f2=[]
    f3=[]
    
    #pkl_file = open('data/data.pkl', 'rb')
    pkl_file = open('server/facialData/input/data.pkl', 'rb')
    regressor_model= pickle.load(pkl_file)
    pkl_file.close()
    ################################################################
    #file = "../../temp/facemask.jpg"
    #file = "server/temp/facemask.jpg"

    file=sys.argv[1]
    img= cv2.imread(file)
    Img=cv2.resize(img,(500,600))
    ################################################################
    
    Gray_img = cv2.cvtColor(Img, cv2.COLOR_BGR2GRAY)
    guass_image =cv2.GaussianBlur(Gray_img,(5,5),3.0,3.0)
    image = Gray_img/(guass_image+1.0)
    
    ga = mean_info(image)
    
    ################################################################
    Lab = cv2.cvtColor(Img, cv2.COLOR_BGR2LAB)  
    #L = Lab[:,:,0]
    # a = Lab[:,:,1]
    b = Lab[:,:,2]
    
    # a_value = mean_info(a)
    b_value = mean_info(b)
    
    ################################################################
     
    CrCb = cv2.cvtColor(Img, cv2.COLOR_BGR2YCR_CB)
    #Y = Lab[:,:,0]
    Cr = CrCb[:,:,1]
    # Cb = CrCb[:,:,2]
    
    Cr_value = mean_info(Cr)
    # Cb_value = mean_info(Cb)
    
    ################################################################
    f1 = np.asarray(b_value, np.float32)/255.0  
    f2 = np.asarray(Cr_value, np.float32)/255.0
    f3 = np.asarray(ga, np.float32)/255.0
    
    fea=np.column_stack((f1,f2,f3))
    
    class_pred=regressor_model.predict(fea)
    class_result1=np.round(class_pred[0],2)*100
    class_result = str(class_result1)
    print(class_result)

if __name__=="__main__":
    main()
  



