/*
 * Creator - Jit Mukherjee
 * Date - 10-04-2023
 * River Sandbank
 */
#include <iostream>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include "opencv2/ximgproc.hpp"
#include <opencv2/opencv.hpp>
#include <vector>
#include <math.h>

using namespace cv;
using namespace std;
using namespace ml;

#define PI 3.14159265

string type2str(int type) {
  string r;

  uchar depth = type & CV_MAT_DEPTH_MASK;
  uchar chans = 1 + (type >> CV_CN_SHIFT);

  switch ( depth ) {
    case CV_8U:  r = "8U"; break;
    case CV_8S:  r = "8S"; break;
    case CV_16U: r = "16U"; break;
    case CV_16S: r = "16S"; break;
    case CV_32S: r = "32S"; break;
    case CV_32F: r = "32F"; break;
    case CV_64F: r = "64F"; break;
    default:     r = "User"; break;
  }

  r += "C";
  r += (chans+'0');

  return r;
}
/*
 *Extract the meta-data values from metadata file 
 */
void read_metadata(string diffrenceFileName, float& nir_multi, float& nir_add, float& swir1_multi, float& swir1_add, 
		   float& swir2_multi,float& swir2_add,float& red_multi,float& red_add, float& green_multi, float& green_add, float& blue_multi,
		   float& blue_add, float& sun_elv)
{
  ifstream infile(diffrenceFileName.c_str());
  string line;
  int number_of_line=0;
  while (getline(infile, line))
  {
    number_of_line++;
  }
  infile.close();
  string** All_data = new string*[number_of_line];
  for(int i = 0; i <number_of_line ; i++)
	  All_data[i] = new string[2];
  for(int i=0;i<number_of_line;i++)
	  for(int j=0;j<2;j++)
		  All_data[i][j]=" ";
  int i=0;
  ifstream infile2(diffrenceFileName.c_str());
  while (getline(infile2, line))
  {
    char * dup = strdup(line.c_str());
    string token_str = " ";
    token_str = string(dup); 
    token_str.erase(std::remove(token_str.begin(), token_str.end(), ' '), token_str.end());
    char *intermediate_char = strdup(token_str.c_str());
    char * token = strtok(intermediate_char, "=");
    int j=0;
    while(token != NULL)
    {
      All_data[i][j] = string(token);
      token = strtok(NULL, " = ");
      j++;
    }
    free(intermediate_char);
    free(token);
    i++;
  }
  infile2.close();
  /*
   * Reading Meta-data done
   * checked okay
   * variables reading from meta file
   */
  for(int i=0;i<number_of_line;i++)
  {
    string first_value = All_data[i][0] ;
    
    if(!first_value.compare("REFLECTANCE_MULT_BAND_5"))
      nir_multi = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_ADD_BAND_5"))
      nir_add = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_MULT_BAND_6"))
      swir1_multi = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_ADD_BAND_6"))
      swir1_add = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_MULT_BAND_7"))
      swir2_multi = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_ADD_BAND_7"))
      swir2_add = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_MULT_BAND_4"))
      red_multi = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_ADD_BAND_3"))
      green_add = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_MULT_BAND_3"))
      green_multi = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_ADD_BAND_2"))
      blue_add = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_MULT_BAND_2"))
      blue_multi = atof(All_data[i][1].c_str());
    else if(!first_value.compare("REFLECTANCE_ADD_BAND_4"))
      red_add = atof(All_data[i][1].c_str());
    else if(!first_value.compare("SUN_ELEVATION"))
      sun_elv = atof(All_data[i][1].c_str());
  }
}
/*
 * Computer the TOA reflectance
 */
void toa_reflectance(Mat& one, Mat& corrected_one, float one_multi, float one_add, float sun_elv)
{
  for(int i=0; i<corrected_one.rows; i++)
  {
    for(int j=0; j<corrected_one.cols; j++)
    { 
      if(type2str(one.type())=="16UC1")
      {
        if(one.at<unsigned short>(i,j)>0)
            corrected_one.at<double>(i,j) = (double)one.at<unsigned short>(i,j);
      }
      else if(type2str(one.type())=="8UC1")
      {
        if((int)one.at<uchar>(i,j)>0)
            corrected_one.at<double>(i,j) = (int)one.at<uchar>(i,j);
      }
      else if(type2str(one.type())=="32FC1")
      {
        if(one.at<float>(i,j)!=0)
            corrected_one.at<double>(i,j) = one.at<float>(i,j);
      }
    }
  }
  for(int i=0; i<corrected_one.rows; i++)
  {
    for(int j=0; j<corrected_one.cols; j++)
    {
      if(corrected_one.at<double>(i,j)>0)
      {
        corrected_one.at<double>(i,j) = (corrected_one.at<double>(i,j)*(double)one_multi+(double)one_add)/(double)sin(sun_elv * (22/7) / 180.0);
      }
      else
        corrected_one.at<double>(i,j) = -2;
    }
  }
}
/*
 * Compute Spectral Ratio
 */
void spectral_ratio(Mat& one, Mat& two, Mat& ratio, float one_multi, float one_add, float two_multi, float two_add, float sun_elv)
{
  Mat corrected_two = Mat::zeros(two.rows, two.cols, DataType<double>::type);
  Mat corrected_one = Mat::zeros(one.rows, one.cols, DataType<double>::type);
  toa_reflectance(one, corrected_one, one_multi, one_add, sun_elv);
  toa_reflectance(two, corrected_two, two_multi, two_add, sun_elv);
  for(int i=0; i<corrected_one.rows; i++)
  {
    for(int j=0; j<corrected_one.cols; j++)
    {
      if(corrected_two.at<double>(i,j)!=-2 && corrected_one.at<double>(i,j)!=-2)
        ratio.at<double>(i,j) = (corrected_one.at<double>(i,j)-corrected_two.at<double>(i,j))
	  /(corrected_one.at<double>(i,j)+corrected_two.at<double>(i,j));
      else
        ratio.at<double>(i,j) = -2;
    }
  }
}
/*
 * Compute Bare Soil Index
 */
void bare_soil(Mat& bare_soil, Mat& NIRimage_5, Mat& SWIR1image_6, Mat& REDimage_4, Mat& BLUEimage_2, 
	       float nir_multi, float nir_add, float swir1_multi, float swir1_add,float red_multi,
	       float red_add, float blue_multi, float blue_add, float sun_elv )
{
  Mat corrected_REDimage_4(REDimage_4.rows, REDimage_4.cols, DataType<double>::type);
  toa_reflectance(REDimage_4, corrected_REDimage_4, red_multi, red_add, sun_elv);
  
  Mat corrected_NIRimage_5(NIRimage_5.rows, NIRimage_5.cols, DataType<double>::type);
  toa_reflectance(NIRimage_5, corrected_NIRimage_5, nir_multi, nir_add, sun_elv);

  
  Mat corrected_SWIR1image_6(SWIR1image_6.rows, SWIR1image_6.cols, DataType<double>::type);
  toa_reflectance(SWIR1image_6, corrected_SWIR1image_6, swir1_multi, swir1_add, sun_elv);

  
  Mat corrected_BLUEimage_2(BLUEimage_2.rows, BLUEimage_2.cols, DataType<double>::type);
  toa_reflectance(BLUEimage_2, corrected_BLUEimage_2, blue_multi, blue_add, sun_elv);
    
  for(int i=0;i<corrected_BLUEimage_2.rows;i++)
  {
    for(int j=0; j<corrected_BLUEimage_2.cols;j++)
    {
      double swir1_ = corrected_SWIR1image_6.at<double>(i,j);
      double red_ = corrected_REDimage_4.at<double>(i,j);
      double nir_ = corrected_NIRimage_5.at<double>(i,j);
      double blue_ = corrected_BLUEimage_2.at<double>(i,j);
      double bare = ((swir1_+red_)-(nir_+blue_))/((swir1_+red_)+(nir_+blue_));
	  bare_soil.at<double>(i,j) = bare;
    }
  }
}
/*
 * For Normalization
 */
double normalize_value(double value, double norm_max, double norm_min, double obs_max, double obs_min)
{
  double normed_value = 0;
  normed_value = ((norm_max-norm_min)/(obs_max-obs_min))*(value-obs_min)+norm_min;
  return normed_value;
}
static void help()
{
    printf("\nThis program demonstrates"
            "Detection of River Separating other Water Bodies\n"
            "\n"
            "Usage:\n file_name <Green> <Red> <NIR> <SWIR1> <SWIR2> <Meta> <River bed threshold> <Water Threshold> <CC Area Threshold (May Be Omitted)> <CMI UP> <CMI Down>\n");
}
int main(int argc, char** argv)
{
    if(argc != 12)
    {
        help();
        return -1;
    }
    /*
     * metadata
     */
    string diffrenceFileName_one = argv[6];
    float swir1_add, swir1_multi, nir_add, nir_multi, red_multi, swir2_multi,swir2_add, red_add, green_add, green_multi,blue_multi,blue_add, sun_angle;
    read_metadata(diffrenceFileName_one,nir_multi,nir_add,swir1_multi,swir1_add,swir2_multi,swir2_add,red_multi,red_add,green_multi,green_add,blue_multi, blue_add,sun_angle);
    Scalar mean,stddev;
    /*
     * MNDWI
     */
    Mat Green = imread(argv[1], CV_LOAD_IMAGE_ANYDEPTH);
    Mat SWIR1 = imread(argv[4], CV_LOAD_IMAGE_ANYDEPTH);
    Mat MNDWI = Mat::zeros(Green.rows, Green.cols, DataType<double>::type);
    spectral_ratio(Green,SWIR1,MNDWI,green_multi,green_add,swir1_multi,swir1_add,sun_angle);
    meanStdDev(MNDWI,mean,stddev,cv::Mat());
    cout<< "MNDWI" << " St Dv: "<< stddev.val[0] <<" Mean: "<<mean.val[0] << endl;
    Mat MNDWI_threshold = Mat::zeros(Green.rows, Green.cols, DataType<double>::type);
    float mndwi_water_thresh = atof(argv[8]);
    for(int i=0;i<MNDWI_threshold.rows;i++)
    {
        for(int j=0;j<MNDWI_threshold.cols;j++)
        {
            if(MNDWI.at<double>(i,j)!=-2)
            {
                if (MNDWI.at<double>(i,j) < mndwi_water_thresh) //0.3
                    MNDWI_threshold.at<double>(i,j) = 0;
                else
                    MNDWI_threshold.at<double>(i,j) = 255;
            }
        }
    }
    imwrite("water_bodies_mndwi.png",MNDWI_threshold);
    /*
     * Morphology
     * dilate
     * skeleton
     */
    MNDWI_threshold.convertTo(MNDWI_threshold, CV_8UC1);
    Mat dilate_mndwi;
    dilate(MNDWI_threshold, dilate_mndwi, getStructuringElement(MORPH_RECT, Size(5, 5)));
    Mat img_thinning_ZS, img_thinning_GH;
    ximgproc::thinning(dilate_mndwi, img_thinning_ZS, ximgproc::THINNING_ZHANGSUEN);
    imwrite("Water_thin_zhan.png", img_thinning_ZS);
    /*
     * Connected Component
     */
    Mat labelImage(MNDWI_threshold.size(), CV_32S);
    Mat stats, centroids;
    int nLabels = connectedComponentsWithStats(img_thinning_ZS, labelImage, stats, centroids, 8);
    cout << "Number of connected components " << nLabels << endl;
    vector<cv::Vec3b> river_colors(nLabels+1);
    river_colors[0] = cv::Vec3b(0,0,0); // background pixels remain black.
    vector<cv::Vec3b> river_definite_colors(nLabels+1);
    river_definite_colors[0] = cv::Vec3b(0,0,0); // background pixels remain black.
    int cc_area_thresh = atoi(argv[9]);
    for (int i=1;i<nLabels;i++) //i=0 is the whole image
    {
        int area = stats.at<int>(i,CC_STAT_AREA);
        if (area > cc_area_thresh)
            river_definite_colors[i] = cv::Vec3b(255, 255, 255);
    }
    Mat img_color_riverDefinite = cv::Mat::zeros(MNDWI_threshold.size(), CV_8UC3);
    for( int y = 0; y < MNDWI_threshold.rows; y++ )
        for( int x = 0; x < MNDWI_threshold.cols; x++ )
        {
            int label = labelImage.at<int>(y, x);
            CV_Assert(0 <= label && label <= nLabels);
            img_color_riverDefinite.at<cv::Vec3b>(y, x) = river_definite_colors[label];
        }
    cvtColor(img_color_riverDefinite, img_color_riverDefinite, CV_BGR2GRAY);
    imwrite("Water_definite_river.png",img_color_riverDefinite);
    /*
     * CMI
     */
    Mat SWIR2 = imread(argv[5], CV_LOAD_IMAGE_ANYDEPTH);
    Mat CMI = Mat::zeros(SWIR2.rows, SWIR2.cols, DataType<double>::type);
    spectral_ratio(SWIR1,SWIR2,CMI,swir1_multi,swir1_add,swir2_multi,swir2_add,sun_angle);
    meanStdDev(CMI,mean,stddev,cv::Mat());
    cout<< "CMI" << " St Dv: "<< stddev.val[0] <<" Mean: "<<mean.val[0] << endl;
    SWIR2.release();
    /*
     * CMI Threshold
     */
    Mat CMI_threshold = Mat::zeros(Green.rows, Green.cols, DataType<double>::type);
    float cmi_up = atof(argv[10]);
    float cmi_down = atof(argv[11]);
    for(int i=0;i<CMI.rows;i++)
    {
        for(int j=0;j<CMI.cols;j++)
        {
            if(CMI.at<double>(i,j)!=-2)
            {
                if (CMI.at<double>(i,j) < cmi_up && CMI.at<double>(i,j) > cmi_down) // use two thresholds
                    CMI_threshold.at<double>(i,j) = 255;
                else
                    CMI_threshold.at<double>(i,j) = 0;
            }
        }
    }
    imwrite("Water_cmi_threshold.png",CMI_threshold);
    /*
     * Connected Component of River Bed and Other Regions
     */
    CMI_threshold.convertTo(CMI_threshold, CV_8UC1);
    Mat labelImage_cmi(CMI_threshold.size(), CV_32S);
    Mat stats_cmi, centroids_cmi;
    int nLabels_cmi = connectedComponentsWithStats(CMI_threshold, labelImage_cmi, stats_cmi, centroids_cmi, 8);
    cout << "Number of connected components " << nLabels_cmi << endl;
    vector<cv::Vec3b> river_bed_colors(nLabels_cmi+1);
    river_bed_colors[0] = cv::Vec3b(0,0,0); // background pixels remain black.
    int river_bed_water_threshold = atoi(argv[7]);
    for (int i=1;i<nLabels_cmi;i++) //i=0 is the whole image
    {
        int start_row = 0;
        int start_column = 0;
        int end_column = 0;
        int end_row = 0;
        if(stats_cmi.at<int>(i,CC_STAT_LEFT )- 5<0)
            start_column = stats_cmi.at<int>(i,CC_STAT_LEFT );
        else
            start_column = stats_cmi.at<int>(i,CC_STAT_LEFT )- 5;

        if(stats_cmi.at<int>(i,CC_STAT_TOP)- 5 < 0)
            start_row = stats_cmi.at<int>(i,CC_STAT_TOP);
        else
            start_row = stats_cmi.at<int>(i,CC_STAT_TOP)- 5;

        if((stats_cmi.at<int>(i,CC_STAT_WIDTH )+ 5 +stats_cmi.at<int>(i,CC_STAT_LEFT)) > CMI_threshold.cols)
            end_column = CMI_threshold.cols;
        else
            end_column = stats_cmi.at<int>(i,CC_STAT_WIDTH )+ 5 +stats_cmi.at<int>(i,CC_STAT_LEFT);

        if((stats_cmi.at<int>(i,CC_STAT_HEIGHT)+ 5 +stats_cmi.at<int>(i,CC_STAT_TOP)) > CMI_threshold.rows)
            end_row = CMI_threshold.rows;
        else
            end_row = stats_cmi.at<int>(i,CC_STAT_HEIGHT)+ 5 +stats_cmi.at<int>(i,CC_STAT_TOP);
        Mat the_region(img_color_riverDefinite,Range(start_row ,end_row) , Range(start_column, end_column));
        /*
         * This part may be omitted. Only presence of water also works.
         */
        int count_water = 0;
        for (int j=0; j < the_region.rows; j++)
        {
            for(int k=0; k < the_region.cols; k++)
            {
                if((int) the_region.at<uchar>(j,k) == 255)
                    count_water++;
            }
        }
        if (count_water > river_bed_water_threshold)
            river_bed_colors[i] = cv::Vec3b(255, 255, 255);
    }
    Mat img_river_bed_colors = cv::Mat::zeros(img_color_riverDefinite.size(), CV_8UC3);
    for( int y = 0; y < CMI_threshold.rows; y++ )
    {
        for( int x = 0; x < CMI_threshold.cols; x++ )
        {
            int label = labelImage_cmi.at<int>(y, x);
            CV_Assert(0 <= label && label <= nLabels_cmi);
            img_river_bed_colors.at<cv::Vec3b>(y, x) = river_bed_colors[label];
        }
    }
    cvtColor(img_river_bed_colors, img_river_bed_colors, CV_BGR2GRAY);
    imwrite("River_bed_th.png",img_river_bed_colors);
}
