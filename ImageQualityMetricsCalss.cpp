#pragma once

#include <opencv2/opencv.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

class ImageQualityMetrics
{
public:

    // ---------------------------------------------------------
    // Mean Squared Error
    // ---------------------------------------------------------
    static double mse(const cv::Mat& image1, const cv::Mat& image2)
    {
        if (image1.size() != image2.size())
            throw std::invalid_argument("Images must have the same dimensions.");

        if (image1.type() != image2.type())
            throw std::invalid_argument("Images must have the same type.");

        cv::Mat diff;
        cv::absdiff(image1, image2, diff);
        diff.convertTo(diff, CV_64F);

        diff = diff.mul(diff);

        return cv::mean(diff)[0];
    }


    // ---------------------------------------------------------
    // PSNR
    // ---------------------------------------------------------
    static double psnr(const cv::Mat& image1,
                       const cv::Mat& image2,
                       double pixelMax = 255.0)
    {
        double mseValue = mse(image1, image2);

        if (mseValue == 0.0)
            return std::numeric_limits<double>::infinity();

        return 10.0 * std::log10(
            (pixelMax * pixelMax) / mseValue
        );
    }


    // ---------------------------------------------------------
    // SSIM
    // ---------------------------------------------------------
    static double ssim(const cv::Mat& image1,
                       const cv::Mat& image2)
    {
        cv::Mat img1, img2;

        if (image1.channels() == 3)
            cv::cvtColor(image1, img1, cv::COLOR_BGR2GRAY);
        else
            img1 = image1;

        if (image2.channels() == 3)
            cv::cvtColor(image2, img2, cv::COLOR_BGR2GRAY);
        else
            img2 = image2;

        img1.convertTo(img1, CV_64F);
        img2.convertTo(img2, CV_64F);

        const double C1 = 6.5025;
        const double C2 = 58.5225;

        cv::Mat mu1, mu2;

        cv::GaussianBlur(
            img1, mu1, cv::Size(11, 11), 1.5
        );

        cv::GaussianBlur(
            img2, mu2, cv::Size(11, 11), 1.5
        );

        cv::Mat mu1Sq = mu1.mul(mu1);
        cv::Mat mu2Sq = mu2.mul(mu2);
        cv::Mat mu1Mu2 = mu1.mul(mu2);

        cv::Mat sigma1Sq;
        cv::Mat sigma2Sq;
        cv::Mat sigma12;

        cv::GaussianBlur(
            img1.mul(img1),
            sigma1Sq,
            cv::Size(11, 11),
            1.5
        );

        sigma1Sq -= mu1Sq;

        cv::GaussianBlur(
            img2.mul(img2),
            sigma2Sq,
            cv::Size(11, 11),
            1.5
        );

        sigma2Sq -= mu2Sq;

        cv::GaussianBlur(
            img1.mul(img2),
            sigma12,
            cv::Size(11, 11),
            1.5
        );

        sigma12 -= mu1Mu2;

        cv::Mat numerator =
            (2.0 * mu1Mu2 + C1).mul(
                2.0 * sigma12 + C2
            );

        cv::Mat denominator =
            (mu1Sq + mu2Sq + C1).mul(
                sigma1Sq + sigma2Sq + C2
            );

        cv::Mat ssimMap;
        cv::divide(numerator, denominator, ssimMap);

        return cv::mean(ssimMap)[0];
    }


    // ---------------------------------------------------------
    // CNR
    // ---------------------------------------------------------
    static double cnr(const cv::Mat& image,
                      const cv::Mat& signalMask,
                      const cv::Mat& backgroundMask)
    {
        cv::Mat gray;

        if (image.channels() == 3)
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        else
            gray = image;

        cv::Scalar signalMean, signalStd;
        cv::Scalar backgroundMean, backgroundStd;

        cv::meanStdDev(
            gray,
            signalMean,
            signalStd,
            signalMask
        );

        cv::meanStdDev(
            gray,
            backgroundMean,
            backgroundStd,
            backgroundMask
        );

        double muS = signalMean[0];
        double sigmaS = signalStd[0];

        double muB = backgroundMean[0];
        double sigmaB = backgroundStd[0];

        return std::abs(muS - muB) /
               std::sqrt(
                   sigmaS * sigmaS +
                   sigmaB * sigmaB
               );
    }


    // ---------------------------------------------------------
    // NRMSE
    // ---------------------------------------------------------
    static double nrmse(const cv::Mat& original,
                         const cv::Mat& compressed)
    {
        if (original.size() != compressed.size())
            throw std::invalid_argument(
                "Images must have the same dimensions."
            );

        double mseValue = mse(original, compressed);
        double rmse = std::sqrt(mseValue);

        double minValue, maxValue;

        cv::minMaxLoc(
            original,
            &minValue,
            &maxValue
        );

        double range = maxValue - minValue;

        if (range == 0.0)
            return std::numeric_limits<double>::infinity();

        return rmse / range;
    }


    // ---------------------------------------------------------
    // SNR
    // ---------------------------------------------------------
    static double snr(const cv::Mat& image,
                      const cv::Mat& signalMask)
    {
        cv::Scalar meanValue;
        cv::Scalar stdValue;

        cv::meanStdDev(
            image,
            meanValue,
            stdValue,
            signalMask
        );

        double mu = meanValue[0];
        double sigma = stdValue[0];

        if (sigma == 0.0)
            return std::numeric_limits<double>::infinity();

        return mu / sigma;
    }


    // ---------------------------------------------------------
    // Laplacian blur
    // ---------------------------------------------------------
    static std::pair<double, bool>
    laplacianBlur(const cv::Mat& image,
                  double threshold = 100.0)
    {
        cv::Mat gray;

        if (image.channels() == 3)
            cv::cvtColor(
                image,
                gray,
                cv::COLOR_BGR2GRAY
            );
        else
            gray = image;

        cv::Mat laplacian;

        cv::Laplacian(
            gray,
            laplacian,
            CV_64F
        );

        cv::Scalar meanValue;
        cv::Scalar stdValue;

        cv::meanStdDev(
            laplacian,
            meanValue,
            stdValue
        );

        double variance =
            stdValue[0] * stdValue[0];

        bool isBlurry =
            variance < threshold;

        return {variance, isBlurry};
    }
};
