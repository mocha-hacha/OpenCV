
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>

int main()
{
    try
    {
        cv::dnn::Net net = cv::dnn::readNetFromONNX("colorizer_concat.onnx");

        if (net.empty())
        {
            std::cout << "Не удалось загрузить модель!" << std::endl;
            return -1;
        }

        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

        std::cout << "Модель успешно загружена!" << std::endl;

        int dimensions[] = {1, 192, 320, 1};

        cv::Mat input(
            4,
            dimensions,
            CV_32F,
            cv::Scalar(0.5)
        );

        net.setInput(input, "input_l");

        cv::Mat output = net.forward();

        std::cout << "Количество измерений: "
                  << output.dims << std::endl;

        std::cout << "Размер результата: ";

        for (int i = 0; i < output.dims; i++)
        {
            std::cout << output.size[i] << " ";
        }

        std::cout << std::endl;

        std::cout << "Тип данных: "
                  << output.type() << std::endl;

        cv::Mat output_2d = output.reshape(1, 192 * 320);

        double minValue, maxValue;

        cv::minMaxLoc(
            output_2d,
            &minValue,
            &maxValue
        );

std::cout << "Минимум: " << minValue << std::endl;
std::cout << "Максимум: " << maxValue << std::endl;

    std::cout << "Минимум: " << minValue << std::endl;
    std::cout << "Максимум: " << maxValue << std::endl;
    }
    catch (const cv::Exception& e)
    {
        std::cout << "Ошибка OpenCV: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}

