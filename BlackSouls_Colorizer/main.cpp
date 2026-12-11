
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>

int main()
{
    cv::dnn::Net net = cv::dnn::readNetFromONNX("colorizer_concat.onnx");

    if (net.empty())
    {
        std::cout << "Не удалось загрузить модель!" << std::endl;
        return -1;
    }

    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    cv::VideoCapture video("video_gameplay.mp4");

    if (!video.isOpened())
    {
        std::cout << "Не удалось открыть видео!" << std::endl;
        return -1;
    }

    int width = static_cast<int>(video.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(video.get(cv::CAP_PROP_FRAME_HEIGHT));

    double fps = video.get(cv::CAP_PROP_FPS);

    cv::VideoWriter writer(
        "output_colorized.mp4",
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        cv::Size(width * 2, height)
    );

    if (!writer.isOpened())
    {
        std::cout << "Не удалось создать выходное видео!" << std::endl;
        return -1;
    }

    double angle = 0.0;
    double scale = 1.0;

    cv::Mat frame;

    while (video.read(frame))
    {
        cv::Mat lab;
        cv::cvtColor(frame, lab, cv::COLOR_BGR2Lab);

        std::vector<cv::Mat> channels;
        cv::split(lab, channels);

        cv::Mat gray = channels[0].clone();

        cv::Mat smallL;
        cv::resize(gray, smallL, cv::Size(320, 192));

        cv::Mat input;
        smallL.convertTo(input, CV_32F, 1.0 / 255.0);

        int sizes[] = {1, 192, 320, 1};

        cv::Mat inputTensor(
            4,
            sizes,
            CV_32F,
            cv::Scalar(0)
        );

        std::memcpy(
            inputTensor.ptr<float>(),
            input.ptr<float>(),
            192 * 320 * sizeof(float)
        );

        net.setInput(inputTensor, "input_l");

        cv::Mat output = net.forward();

        cv::Mat predicted(
            192,
            320,
            CV_32FC2,
            output.ptr<float>()
        );

        std::vector<cv::Mat> predictedChannels;
        cv::split(predicted, predictedChannels);

        cv::Mat a;
        cv::Mat b;

        predictedChannels[0].convertTo(a, CV_8U, 128.0, 128.0);
        predictedChannels[1].convertTo(b, CV_8U, 128.0, 128.0);

        cv::resize(a, a, frame.size());
        cv::resize(b, b, frame.size());

        cv::Mat colorLab;
        cv::merge(
            std::vector<cv::Mat>{channels[0], a, b},
            colorLab
        );

        cv::Mat colorFrame;
        cv::cvtColor(colorLab, colorFrame, cv::COLOR_Lab2BGR);

        cv::Mat transform = cv::getRotationMatrix2D(
            cv::Point2f(width / 2.0f, height / 2.0f),
            angle,
            scale
        );

        cv::Mat transformed;
        cv::warpAffine(
            colorFrame,
            transformed,
            transform,
            frame.size()
        );

        cv::Mat grayBGR;
        cv::cvtColor(gray, grayBGR, cv::COLOR_GRAY2BGR);

        cv::Mat result;
        cv::hconcat(grayBGR, transformed, result);

        cv::namedWindow("Black Souls Colorizer", cv::WINDOW_NORMAL);
        cv::resizeWindow("Black Souls Colorizer", 1000, 400);
        cv::imshow("Black Souls Colorizer", result);

        writer.write(result);

        int key = cv::waitKey(1);

        if (key == 27)
        {
            break;
        }
        else if (key == 'r')
        {
            angle += 15.0;
        }
        else if (key == 't')
        {
            angle += 180.0;
        }
        else if (key == '+')
        {
            scale += 0.1;
        }
        else if (key == '-')
        {
            scale = std::max(0.1, scale - 0.1);
        }
    }

    video.release();
    writer.release();
    cv::destroyAllWindows();

    std::cout << "Обработка завершена!" << std::endl;

    return 0;
}
