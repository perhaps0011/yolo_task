#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :yolo_trans.py
# @Time      :2025/7/2 11:18:42
# @Author    :雨霓同学
# @Project   :SafeYolo
# @Function  :将原始标注的数据转为yolo格式，划分训练集和测试集验证集，组织数据到指定的位置，生成配置文件
import argparse
from pathlib import Path
import sys

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import yaml  #  处理yaml文件的
import shutil # 拷贝复制用的
import logging
from typing import List, Union, Dict, Any, Tuple

from sklearn.model_selection import train_test_split  # 数据集划分


from utils.common.performance_utils import time_it
from utils.common.logging_utils import get_logger
from utils.common.paths import (ROOT_DIR,
                YOLO_STAGED_LABELS_DIR,
                CONFIGS_DIR,
                LOGGING_DIR,
                DATA_DIR
                )

from utils.data_converter.service import convert_data_to_yolo

logger = logging.getLogger("YOLO DataConversion")

class YOLODatasetProcessor:
    """
    一个集成类，负责
    1. 协调调用原始标注到Yolo Txt格式的转换或直接复制已有的YOLO标签
    2. 划分原始图像和标签为训练集，测试集，验证集
    3. 生成data.yaml配置文件
    """
    def __init__(self,
                dataset_name: str = "default",
                train_rate: float = 0.8, val_rate: float = 0.1,
                annotation_format: str = "pascal_voc",
                final_classes_order: Union[List[str], None] = None,
                coco_task: str = "detection",
                coco_cls91to80: bool = False,
                ):
        # ==================== 数据集配置 ====================
        self.dataset_name = dataset_name
        self.dataset_root = DATA_DIR / "raw" / dataset_name

        # 固定的子目录名（用户必须遵守）
        self.raw_images_path = self.dataset_root / "images"
        self.raw_annotations_path = self.dataset_root / "annotations"


        self.project_root_path = ROOT_DIR
        self.yolo_staged_labels_path = YOLO_STAGED_LABELS_DIR
        self.output_data_path = DATA_DIR
        self.config_path = CONFIGS_DIR

        self.annotation_format = annotation_format
        self.coco_task = coco_task
        self.coco_cls91to80 = coco_cls91to80
        self.classes: List[str] = final_classes_order
        self.train_rate = train_rate
        self.val_rate = val_rate
        self.test_rate = 1 - train_rate - val_rate

        if not (0.0 <= self.train_rate <= 1.0 and
                0.0 <= self.val_rate <= 1.0 and
                0.0 <= self.test_rate <= 1.0 and
                self.train_rate + self.val_rate + self.test_rate - 1.0 <= 1e-6
        ):
            logger.error("训练集、验证集和测试集的比例之和必须等于1.0或者配置比例无效，请检查配置")
            raise ValueError("训练集、验证集和测试集的比例之和必须等于1.0或者配置比例无效，请检查配置")

        self.config_path.mkdir(parents=True, exist_ok=True)
        self.output_dirs: Dict[str, Dict[str, Path]] = {
            "train": {"images": self.output_data_path / "train" / "images",
                    "labels": self.output_data_path / "train" / "labels"
                    },
            "val": {"images": self.output_data_path / "val" / "images",
                    "labels": self.output_data_path / "val" / "labels"
                    },
            "test": {"images": self.output_data_path / "test" / "images",
                    "labels": self.output_data_path / "test" / "labels"
                    }

        }

    # 检查暂存区中是否有标签文件
    def _check_staged_data_existence(self):
        """
        检查咱村去Raw_images_dir, yolo_staged_labels_dir中图像和yolo标签是否存在，
        :return:
        """
        if not self.yolo_staged_labels_path.exists() or not any(self.yolo_staged_labels_path.glob("*.txt")):
            logger.error(f"YOLO标签暂存目录：'{self.yolo_staged_labels_path}'不存在或者标签文件为空，请检查配置")
            raise FileNotFoundError("暂存区中不存在标签文件，请检查配置")

        # 确保raw_images_dir中图像
        if not self.raw_images_path.exists() or not any(self.raw_images_path.glob("*.jpg")):
            logger.error(f"原始图像暂存目录：'{self.raw_images_path}'不存在或者图像文件为空，请检查配置")
            raise FileNotFoundError("暂存区中不存在图像文件，请检查配置")

        logger.info(f"原始数据暂存区通过检查，图像位于：{self.raw_images_path.relative_to(ROOT_DIR)},"
                    f"YOLO标签位于：{self.yolo_staged_labels_path.relative_to(ROOT_DIR)}")

    # 确保最终划分后的训练集，测试集，验证集的目录结构正确
    def _ensure_output_dirs_exist(self):
        for split_info in self.output_dirs.values():
            for dir_path in split_info.values():
                dir_path.mkdir(parents=True, exist_ok=True)
                logger.debug(f"已经创建或确认目录存在：{dir_path.relative_to(ROOT_DIR)}")
        logger.info("数据集划分目录结构已确认")

    # 查找暂存区中所有的YOLO标签文件 以及 对应图像文件
    def _find_matching_files(self) -> List[Tuple[Path, Path]]:
        """
        查找暂存区中所有的YOLO标签文件 以及 对应图像文件
        :return: 返回一个列表
        """
        txt_files = list(self.yolo_staged_labels_path.glob("*.txt"))
        if not txt_files:
            logger.warning(f"在暂存区 '{self.yolo_staged_labels_path.relative_to(ROOT_DIR)}' "
                        f"中未找到任何YOLO标签文件")
            return []

        matching_pairs: List[Tuple[Path, Path]] = []
        img_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
        for txt_file in txt_files:
            found_image = False
            for ext in img_extensions:
                img_name_stem = txt_file.stem
                image_path = self.raw_images_path / (img_name_stem + ext)
                if image_path.exists():
                    matching_pairs.append((image_path, txt_file))
                    found_image = True
                    break
            if not found_image:
                logger.warning(f"未在'{self.raw_images_path.relative_to(ROOT_DIR)}'"
                            f"中找到匹配的图像文件'{txt_file.name}',跳过此文件")
        if not matching_pairs:
            logger.warning(f"在暂存区 '{self.yolo_staged_labels_path.relative_to(ROOT_DIR)}' "
                        f"中未找到任何匹配的图像和标签文件")
        else:
            logger.info(f"找到 {len(matching_pairs)} 个匹配的图像和标签文件")
        return matching_pairs

    def _split_and_process_data(self, matching_pairs: List[Tuple[Path, Path]]):
        """
        将数据集进行划分，分为训练集测试集和验证集
        :param matching_pairs: （YOLO TXT文件路径，和匹配的图像路径）列表
        :return:
        """
        if not matching_pairs:
            logger.warning("没有数据集可供划分，请检查配置")
            return

        label_files = [pair[1] for pair in matching_pairs]
        image_paths = [pair[0] for pair in matching_pairs]

        if len(matching_pairs) < 3:
            logger.warning(f"数据集数量过少 {len(matching_pairs)}，无法进行有效分割，将所有数据分配给训练集")
            self._process_single_split(label_files, image_paths, "train")
            return

        # 第一次划分，训练集  VS 临时集（验证集 + 测试集）
        train_labels, temp_labels,train_images, temp_images = train_test_split(
            label_files, image_paths, train_size=self.train_rate,
            random_state=42, shuffle=True)
        val_labels, test_labels, val_images, test_images = [], [], [], []

        # 第二次划分，临时集 进行二次划分
        if temp_labels:
            remaining_rate = self.val_rate + self.test_rate
            if remaining_rate == 0 or len(temp_labels) < 2:
                val_labels,val_images = temp_labels, temp_images
                logger.warning(f"第一次划分之后，剩余数据集数量过少 {len(temp_labels)}或者剩余比例为0，"
                            f"无法进行有效分割，将所有数据分配给验证集")
            else:
                val_ration_in_temp = self.val_rate / remaining_rate
                if abs(val_ration_in_temp) < 1e-6:
                    test_labels, test_images = temp_labels, temp_images
                    logger.info("验证集比例为0，所有剩余数据分配给测试集")
                elif abs(val_ration_in_temp - 1) < 1e-6:
                    val_labels, val_images = temp_labels, temp_images
                    logger.info("测试集比例为0，所有剩余数据分配给验证集")
                else:
                    val_labels, test_labels, val_images, test_images = train_test_split(
                        temp_labels, temp_images, train_size=val_ration_in_temp,
                        random_state=42, shuffle=True)

        logger.info(f"数据集划分完成，具体结果如下")
        logger.info(f"训练集：{len(train_labels)} 个标签文件，{len(train_images)} 个图像文件")
        logger.info(f"验证集：{len(val_labels)} 个标签文件，{len(val_images)} 个图像文件")
        logger.info(f"测试集：{len(test_labels)} 个标签文件，{len(test_images)} 个图像文件")

        self._process_single_split(train_labels, train_images, "train")
        self._process_single_split(val_labels, val_images, "val")
        self._process_single_split(test_labels, test_images, "test")

    def _process_single_split(self, label_files: List[Path], image_paths: List[Path], split_name: str):
        """
        处理单个数据集的分割，复制图像和YOLO标签到指定的位置
        :param label_files:
        :param image_paths:
        :param split_name:
        :return:
        """
        logger.info(f"正在处理 {split_name} 数据集,共{len(label_files)} 个标签文件，{len(image_paths)} 个图像文件")
        target_img_dir = self.output_dirs[split_name]["images"]
        target_label_dir = self.output_dirs[split_name]["labels"]

        target_img_dir.mkdir(parents=True, exist_ok=True)
        target_label_dir.mkdir(parents=True, exist_ok=True)

        copied_images_count = 0
        failed_images_count = 0

        for image_path in image_paths:
            new_image_path = target_img_dir / image_path.name
            try:
                shutil.copy(image_path, new_image_path)
                copied_images_count += 1
                logger.debug(f"复制图像文件 {image_path.name} 到 '{new_image_path.relative_to(ROOT_DIR)}' 成功")
            except Exception as e:
                failed_images_count += 1
                logger.error(f"复制图像文件 {image_path.name} 失败，错误信息为 {e}")
        logger.info(f"复制图像文件完成，共成功复制 {copied_images_count} 个文件，失败 {failed_images_count} 个文件")

        copied_labels_count = 0
        failed_labels_count = 0
        for label_file_path in label_files:
            new_label_file = target_label_dir / label_file_path.name
            try:
                shutil.copy(label_file_path, new_label_file)
                copied_labels_count += 1
                logger.debug(f"复制标签文件 {label_file_path.name} 到 '{new_label_file.relative_to(ROOT_DIR)}' 成功")
            except Exception as e:
                failed_labels_count += 1
                logger.error(f"复制标签文件 {label_file_path.name} 失败，错误信息为 {e}")
        logger.info(f"复制标签文件完成，共成功复制 {copied_labels_count} 个文件，失败 {failed_labels_count} 个文件")

    # 生成YOLO格式的data.yaml配置文件
    def _generate_data_yaml(self):
        """
        生成YOLO格式的data.yaml文件
        :return:
        """
        abs_data_path = self.output_data_path.absolute()
        train_images_abs_path = (self.output_dirs["train"]["images"]).resolve()
        val_images_abs_path = (self.output_dirs["val"]["images"]).resolve()
        test_images_abs_path = (self.output_dirs["test"]["images"]).resolve()

        data_yaml_content: Dict[str, Any] = {
            "path": str(abs_data_path),
            "train": str(train_images_abs_path),
            "val": str(val_images_abs_path),
            "test": str(test_images_abs_path),
            "nc": len(self.classes),
            "names": self.classes
        }
        yaml_path = self.config_path / "data.yaml"
        try:
            with open(yaml_path, "w", encoding="utf-8") as f:
                yaml.dump(data_yaml_content, f, default_flow_style=None,sort_keys=False,allow_unicode=True)
            logger.info(f"已生成数据配置文件 {yaml_path.relative_to(ROOT_DIR)}")
            yaml_content_str = yaml.dump(data_yaml_content, default_flow_style=None, sort_keys=False, allow_unicode=True)
            logger.info(f"数据配置文件内容如下：\n{yaml_content_str}")
        except Exception as e:
            logger.error(f"生成数据配置文件 {yaml_path.relative_to(ROOT_DIR)} 失败，错误信息为 {e}")

    @time_it(iterations=1,name="数据准备与划分",logger_instance=logger)
    def process_data(self):
        """
        执行整个数据集准备和划分流程
        :return:
        """
        logger.info(f"开始进行数据处理流程".center(50, "="))
        try:
            logger.info(f"数据处理流程开始，处理原始标注数据 {self.annotation_format.upper()} 格式，"
                        f"数据集：{self.dataset_name}")
            # 处理之前应当清理,上一次生成对文件
            if self.annotation_format != 'yolo': # 只有非YOLO格式才需要清理
                if self.yolo_staged_labels_path.exists():
                    shutil.rmtree(self.yolo_staged_labels_path)
                    logger.info(f"已清理YOLO格式的临时标签文件，"
                                f"路径为：{self.yolo_staged_labels_path.relative_to(ROOT_DIR)}")
                self.yolo_staged_labels_path.mkdir(parents=True, exist_ok=True)
            if self.annotation_format == "yolo":
                if not self.classes:
                    logger.error(f"当 annotation_format 为 yolo格式，必须要配置 final_classes_order 参数，")
                    return

                # ✅ 修复：使用实例路径而不是全局路径
                self.yolo_staged_labels_path = self.raw_annotations_path
                logger.info("检测到原生YOLO格式数据，将直接使用原始数据，YOLO标签暂存目录已经指向原始标签目录")
                if not any(self.yolo_staged_labels_path.glob("*.txt")):
                    logger.critical(f"未找到YOLO格式的标签文件，请检查数据集，"
                                    f"路径为：{self.yolo_staged_labels_path.relative_to(ROOT_DIR)}")
                    return
            elif self.annotation_format in ["coco", "pascal_voc"]:

                # ✅ 修复：使用实例路径而不是全局路径
                if not self.raw_images_path.exists() or not any(self.raw_images_path.iterdir()):
                    logger.critical(f"未找到原始图像数据，请检查数据集，"
                                    f"路径为：{self.raw_images_path.relative_to(ROOT_DIR)}")
                    return
                if not self.raw_annotations_path.exists() or not any(self.raw_annotations_path.iterdir()):
                    logger.critical(f"未找到原始标注数据，请检查数据集，"
                                    f"路径为：{self.raw_annotations_path.relative_to(ROOT_DIR)}")
                    return

                # ✅ 修复：直接使用实例路径
                from utils.data_converter.registry import ConvertOptions
                options = ConvertOptions(
                    classes=self.classes if self.annotation_format == "pascal_voc" else None,
                    coco_task=self.coco_task,
                    coco_cls91to80=self.coco_cls91to80
                )
                self.classes = convert_data_to_yolo(input_dir=self.raw_annotations_path,
                        output_labels_dir = self.yolo_staged_labels_path,
                        annotation_format=self.annotation_format,
                        options=options)

                # 检查一下转换结果
                if not self.classes:
                    logger.critical(f"未找到任何类别，请检查数据集，"
                                    f"路径为：{self.raw_annotations_path.relative_to(ROOT_DIR)}")
                    return
                logger.info(f"{self.annotation_format.upper()}格式数据转换成YOLO格式成功"
                            f"已生成 {len(self.classes)} 个类别,具体内容为：{self.classes}")
            else:
                logger.critical(f"暂不支持 {self.annotation_format.upper()} 格式数据转换，请选择正确的格式")
                return

            # 检查暂存区数据
            self._check_staged_data_existence()

            # 查找匹配的文件
            matching_paris = self._find_matching_files()
            if not matching_paris:
                logger.critical(f"未找到匹配的文件，请检查数据集，"
                                f"路径为：{self.yolo_staged_labels_path.relative_to(ROOT_DIR)}")
                return

            # 执行数据集划分
            self._split_and_process_data(matching_paris)

            # 生成yaml文件
            self._generate_data_yaml()

        except Exception as e:
            logger.critical(f"数据处理流程失败，错误信息为 {e}",exc_info=True)
        finally:
            logger.info(f"数据处理流程结束".center(50, "="))

# 构建一个辅助函数
def _clean_and_initialize_dirs(processor_instance:YOLODatasetProcessor):
    logger.info(f"开始清理旧数据集目录".center(50, "="))
    for split_name, split_info in processor_instance.output_dirs.items():
        for dir_type,dir_path in split_info.items():
            if dir_path.exists():
                shutil.rmtree(dir_path,ignore_errors=True)
                logger.info(f"已清理旧数据集'{split_name}','{dir_type} "
                            f"目录: {dir_path.relative_to(ROOT_DIR)}'")
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"已初始化新数据集 '{split_name} ','{dir_type}'"
                        f"目录: {dir_path.relative_to(ROOT_DIR)}'")
    data_yaml_file = CONFIGS_DIR / "data.yaml"
    if data_yaml_file.exists():
        data_yaml_file.unlink()
        logger.info(f"已清理旧数据集配置文件: {data_yaml_file.relative_to(ROOT_DIR)}")
    logger.info(f"数据集目录清理完毕".center(50, "="))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 数据集处理工具",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        "--dataset", type=str, default="rsod",
        help="数据集名称，对应 data/raw/ 下的子目录名"
    )

    parser.add_argument("--format", type=str,
                        default="pascal_voc",
                        choices=["coco", "pascal_voc", "yolo"],
                        help="支持的数据集标注格式，coco, pascal_voc, yolo")

    parser.add_argument("--train_rate", type=float, default=0.7, help="训练集占比,默认0.8")
    parser.add_argument("--valid_rate", type=float, default=0.2, help="验证集占比,默认0.1")
    parser.add_argument("--classes",type=str,
                        nargs="+", # 允许一个或多个字符串作为列表
                        default=None,
                        help="类别名称列表，以空格分开，例如：--classes class1 class2 class3 \n"
                            "当 --format 为 yolo 时, 必须提供该参数"
                            "当 --format 为 coco 时， 此参数会被忽略"
                            "当 --format 为 pascal_voc 时，可选提供，不指定则使用自动模式"
                        )
    parser.add_argument("--coco_task", type=str,
                        default="segmentation",
                        choices=["detection", "segmentation"],
                        help="COCO任务类型，可选：detection, segmentation")
    parser.add_argument("--coco_cls91to80",default=False,
                        action="store_true", help="将COCO 91类映射 80类")

    args = parser.parse_args()

    # === 最关键的修改：在应用程序入口点调用 setup_logger 配置根 Logger ===
    # 这里的 log_level 将控制所有通过根 Logger 输出的最低日志级别 (例如控制台)。
    # 文件日志级别在 setup_logger 内部设置为 DEBUG。
    logger = get_logger(
        base_path=LOGGING_DIR,
        log_type="yolo_trans",
        model_name=None, # 如果不需要特定模型名，可以保持 None
        temp_log=False,
    )
    # 确保主脚本的 logger 也能正常工作
    # main_script_logger = logging.getLogger(__name__)
    # main_script_logger.info("命令行参数解析完成。")


    processor = YOLODatasetProcessor(
                                    dataset_name=args.dataset,  # ✅ 新增：传入dataset参数
                                    train_rate=args.train_rate,
                                    val_rate=args.valid_rate,
                                    annotation_format=args.format,
                                    final_classes_order=args.classes,
                                    coco_task=args.coco_task,
                                    coco_cls91to80=args.coco_cls91to80
                                    )

    # 清理和初始化目录，不再传递 logger 参数
    _clean_and_initialize_dirs(processor)

    processor.process_data()

    # 打印最终输出结果，使用 main_script_logger
    logger.info("所有数据处理流程完成，请检查以下路径文件")
    logger.info(f"训练集图像目录：{processor.output_dirs['train']['images'].relative_to(ROOT_DIR)}")
    logger.info(f"训练集标注文件：{processor.output_dirs['train']['labels'].relative_to(ROOT_DIR)}")
    logger.info(f"验证集图像目录：{processor.output_dirs['val']['images'].relative_to(ROOT_DIR)}")
    logger.info(f"验证集标注文件：{processor.output_dirs['val']['labels'].relative_to(ROOT_DIR)}")
    logger.info(f"测试集图像目录：{processor.output_dirs['test']['images'].relative_to(ROOT_DIR)}")
    logger.info(f"测试集标注文件：{processor.output_dirs['test']['labels'].relative_to(ROOT_DIR)}")
    logger.info(f"数据集配置文件：{processor.config_path.relative_to(ROOT_DIR)}")
    logger.info(f"详细的日志文件位于: {LOGGING_DIR.relative_to(ROOT_DIR)}")
    logger.info(f"接下来请执行数据验证脚本 yolo_validate.py 以验证数据转换是否正确")