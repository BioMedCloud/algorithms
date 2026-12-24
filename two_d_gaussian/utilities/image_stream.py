# 这是一个工具类，用于导入若干幅图像，兼容多种文件类型

from typing import List, Union, Iterator, Optional, TypeVar
import os
import re  # 用于处理正则表达式
from numpy.typing import NDArray
import numpy as np
from PIL import Image
import tifffile as tiff
import h5py  # For matlab file (version >= 7.3) support
from scipy.io import loadmat  # For matlab file (version < 7.3) support
import copy

supported_file_types = ['tif', 'tiff', 'png', 'jpg', 'npy', 'mat']

T = TypeVar('T')

class ImageStream:
    def __init__(self, type: str, file: str='', data=None, sub_streams=[]):
        self.type = type
        self.file = file
        self.data = data
        self.sub_streams = sub_streams if sub_streams is not None else []
        self.process = 0  # 读取进度，调用get_frames后会自动增加
        self.ended = False
        self.length = None
        self.image_shape = None
        self.iterator = None
        self._tif = None
        # self.drop_frames: int = 0
        # self.get_frames(self.drop_frames, skip=True)

    def reset(self):
        self.process = 0
        self.ended = False
        if self.type == 'merge':
            for sub_stream in self.sub_streams:
                sub_stream.reset()
        # self.get_frames(self.drop_frames, skip=True)
    
    def pre_process(self, data):  # Run when data loaded
        return data
    
    def post_process(self, frame):  # Run before frames output
        return frame
    
    @staticmethod
    def add_considering_none(a: Optional[T], b: Optional[T]) -> Optional[T]:
        if a is None or b is None:
            return None
        return a + b
    
    def __len__(self) -> Optional[int]:  # Use len(stream) to call this function. 谨慎使用，因为如果文件流或子文件流是mat、npy、tif之类的需要从硬盘读取数据的类型，调用此函数可能需要从磁盘载入完整数据，这很耗时
        if not self.length is None:
            return self.length
        
        if self.type == 'merge':
            sum = 0
            for sub_stream in self.sub_streams:
                sum = ImageStream.add_considering_none(sum, len(sub_stream))
            self.length = sum
        elif self.type == 'numpy':
            self.length = len(self.data)
        elif self.type == 'tif':
            with tiff.TiffFile(self.file) as tif:
                result = len(tif.pages)
            self.length = result
        elif self.type == 'image':
            self.length = 1
        elif self.type == 'npy':
            if self.data is None:
                array = np.load(self.file)
                if len(array.shape) == 2:
                    array = np.array([array])
                self.length = len(array)
                self.image_shape = array.shape[1:]
            else:
                self.length = len(self.data)
                self.image_shape = self.data.shape[1:]
        elif self.type == 'mat':
            try:
                with h5py.File(self.file, 'r') as f:
                    array = f
            except OSError:  # mat version may < 7.3
                array = loadmat(self.file)
            array = self.pre_process(array)
            self.length = array.shape[0]
            self.image_shape = array.shape[1:]
        elif self.type in ['iterator']:  # 无法得知总帧数
            pass
        else:
            raise ValueError("Unexpected type of image stream")
        
        return self.length
    
    def get_image_shape(self) -> List[int]:  # 谨慎使用，因为如果文件流或子文件流是mat、npy、tif之类的需要从硬盘读取数据的类型，调用此函数可能需要从磁盘载入完整数据，这很耗时
        if not self.image_shape is None:
            return self.image_shape

        if self.type == 'numpy':
            self.image_shape = self.data.shape[1:]
        
        elif self.type == 'merge':
            self.image_shape = self.sub_streams[0].get_image_shape()
        
        elif self.type == 'tif':
            with tiff.TiffFile(self.file) as tif:
                self.image_shape = tif.pages[0].shape
        
        elif self.type == 'image':
            self.image_shape = np.array([Image.open(self.file)]).shape  # 可以分情况使用更高效的方法
        
        elif self.type == 'npy':
            if self.data is None:
                array = np.load(self.file)
                if len(array.shape) == 2:
                    array = np.array([array])
                self.length = len(array)
                self.image_shape = array.shape[1:]
            else:
                self.length = len(self.data)
                self.image_shape = self.data.shape[1:]

        elif self.type == 'mat':
            try:
                with h5py.File(self.file, 'r') as f:
                    array = f
            except OSError:  # mat version may < 7.3
                array = loadmat(self.file)
            array = self.pre_process(array)
            self.length = array.shape[0]
            self.image_shape = array.shape[1:]
        
        elif self.type in ['iterator']:  # 无法得知尺寸
            pass

        else:
            raise ValueError("Unexpected type of image stream")
        
        return self.image_shape

    def get_frames(self, n: int, skip: bool=False):  # 获取若干帧。如果 skip 为 True，则直接跳过相应数量的帧，不返回数据
        if self.ended or n == 0:
            return np.array([])
        
        if self.type == 'numpy':
            end = min(self.process + n, len(self.data))
            if skip:
                self.process = end
                if self.process >= len(self.data):
                    self.ended = True
                return None
            frames = self.data[self.process:end]
            self.process = end
            if self.process >= len(self.data):
                self.ended = True
            return self.post_process(frames)
        
        if self.type == 'merge':
            total_skipped = 0
            frames_list = []

            while self.process < len(self.sub_streams) and total_skipped < n:
                sub_stream = self.sub_streams[self.process]
                need = n - total_skipped

                if skip:
                    before = sub_stream.process
                    sub_stream.get_frames(need, skip=True)
                    skipped = sub_stream.process - before
                    total_skipped += skipped
                    if sub_stream.ended:
                        self.process += 1
                    continue

                new_frames = sub_stream.get_frames(need, skip=False)
                if new_frames is not None and len(new_frames) > 0:
                    frames_list.append(new_frames)
                    total_skipped += len(new_frames)
                if sub_stream.ended:
                    self.process += 1
                if total_skipped >= n:
                    break

            if self.process >= len(self.sub_streams) or (len(self.sub_streams) > 0 and self.sub_streams[-1].ended):
                self.ended = True

            if skip:
                return None
            if len(frames_list) == 0:
                return np.array([])
            frames = np.concatenate(frames_list, axis=0)
            return self.post_process(frames)
        
        if self.type == 'tif':
            # cache tif handle to avoid reopening/parsing metadata every call
            if self._tif is None:
                self._tif = tiff.TiffFile(self.file)

            tif = self._tif
            n_pages = len(tif.pages)
            end = min(self.process + n, n_pages)

            if skip:
                self.process = end
                self.ended = (self.process >= n_pages)
                return None

            frames = np.array([tif.pages[k].asarray() for k in range(self.process, end)])
            self.process = end
            self.ended = (self.process >= n_pages)
            return self.post_process(frames)
        
        if self.type == 'image':
            self.ended = True
            self.process = 1
            return None if skip else self.post_process(np.array([Image.open(self.file)]))
        
        if self.type in ['mat', 'npy']:
            if self.type == 'npy':
                if self.data is None:
                    data = np.load(self.file)
                    data = self.pre_process(data)
                    if len(data.shape) == 2:
                        data = np.array([data])
                    self.data = data
            elif self.type == 'mat':
                if self.data is None:
                    try:
                        with h5py.File(self.file, 'r') as f:
                            self.data = self.pre_process(f)
                    except OSError:  # mat version may < 7.3
                        data = loadmat(self.file)
                        self.data = self.pre_process(data)
            frames = self.data[self.process: self.process + n]
            self.process += len(frames)
            if self.process >= len(self.data):
                self.ended = True
                self.data = None
            return None if skip else self.post_process(frames)
        
        if self.type == 'iterator':  # 迭代器
            frames = []
            if n > 0:
                for frame in self.iterator:
                    frames.append(frame)
                    if len(frames) >= n:
                        break
            frames = np.array(frames)
            self.process += len(frames)
            if len(frames) < n:
                self.ended = True
            if self.image_shape is None and len(frames) > 0:
                self.image_shape = frames.shape[1:]
            return None if skip else self.post_process(frames)
        
        raise ValueError("Unexpected type of image stream")

    def __copy__(self):  # 浅拷贝，使用 copy.copy(stream) 调用 
        stream = ImageStream(self.type)
        stream.file = self.file
        stream.data = self.data
        stream.sub_streams = self.sub_streams
        stream.process = self.process
        stream.ended = self.ended
        stream.length = self.length
        stream.image_shape = self.image_shape
        stream.iterator = self.iterator
        # stream.drop_frames = self.drop_frames
        return stream

    def __deepcopy__(self, memo):  # 深拷贝，使用 copy.deepcopy(stream) 调用 
        stream = self.__copy__()
        if not stream.data is None:
            stream.data = np.array(stream.data)
        stream.sub_streams = copy.deepcopy(stream.sub_streams)
        if not stream.image_shape is None:
            stream.image_shape = (i for i in stream.image_shape)
        stream.iterator = copy.deepcopy(stream.iterator)
        
        return stream
    
    # def drop(self, n: int):  # 舍弃前面的若干帧，返回一个新文件流，原文件流不受影响
    #     stream = self.__copy__()
    #     stream.drop_frames += n
    #     stream.reset()
    #     return stream

def extract_number_from_file_name(
        filename: str,
        regular_expression_before_number: str='',
        regular_expression_after_number: str='',
        number_match_group: int=1) -> Optional[int]:
    match = re.search(regular_expression_before_number + '(\\d+)' + regular_expression_after_number, filename)
    if match:
        return int(match.group(number_match_group))
    return None

def sort_by_key(list: T, keys: List[Union[int, float]]) -> T:
    return [x for _, x in sorted(zip(keys, list))]

# Search numbered files in a folder.
# For instance, assume the folder contains a0.png, a1.png, a2.png, ..., a10.png and nothing else. Set the option extensions=['png'] and left other options default. It will return a list ['a0.png', 'a1.png', 'a2.png', ..., 'a10.png'].
# Note that the function is smart enough to put '10' after '2'.
def search_numbered_files_in_folder(path: str,
                                    regular_expression_before_number: Optional[str]=None,  # If you don't know about regular expressions, left this option default.
                                    regular_expression_after_number: Optional[str]=None,  # If you don't know about regular expressions, left this option default.
                                    string_before_number: Optional[str]=None,  # If you know the string before number, left regular_expression_before_number None and use this option.
                                    string_after_number: Optional[str]=None,  # If you allow some extensions after number (The string between number and extension can only be '.'), left regular_expression_after_number None and use this option.
                                    extensions: Optional[List[str]]=None,  # If you know the string before number, left regular_expression_before_number None and use this option.
                                    string_between_number_and_extension: str='.',  # This option valids only when both regular_expression_after_number and string_after_number are None.
                                    number_match_group: int=1,  # If you don't know about regular expressions, left this option default.
                                    print_keys: bool=False) -> List[str]:
    if regular_expression_before_number is None:
        if string_before_number is None:
            regular_expression_before_number = ''
        else:
            regular_expression_before_number = '$' + re.escape(string_before_number)
    if regular_expression_after_number is None:
        if not string_after_number is None:
            regular_expression_after_number = re.escape(string_after_number) + '$'
        elif not extensions is None:
            assert isinstance(extensions, list) and len(extensions) > 0
            regular_expression_after_number = re.escape(string_between_number_and_extension) + '(' + extensions[0]
            for e in extensions[1:]:
                regular_expression_after_number += '|' + e
            regular_expression_after_number += ')$'
        else:
            regular_expression_after_number = ''
    if not path[-1] in ['/', '\\']:
        path += '/'
    file_names = []
    keys = []
    for file_name in os.listdir(path):
        key = extract_number_from_file_name(file_name,
                                            regular_expression_before_number,
                                            regular_expression_after_number,
                                            number_match_group)
        if not key is None:
            file_names.append(file_name)
            keys.append(key)

    if print_keys:
        print('keys =', keys)
    file_names: List[str] = sort_by_key(file_names, keys)
    return file_names

def merge(image_streams: List[ImageStream]) -> ImageStream:
    return ImageStream('merge', sub_streams=image_streams)

def from_numpy(data: NDArray[Union[np.int32, np.int64, np.float32, np.float64]]) -> ImageStream:
    if len(data.shape) == 2:
        data = np.array([data])
    return ImageStream('numpy', data=data)

def from_file(file: str) -> ImageStream:
    file_lower = file.lower()

    if file_lower.endswith(('.tif', '.tiff')):
        return ImageStream('tif', file=file)

    if file_lower.endswith(('.png', '.jpg', '.jpeg')):
        return ImageStream('image', file=file)

    if file_lower.endswith('.npy'):
        return ImageStream('npy', file=file)

    if file_lower.endswith('.mat'):
        return ImageStream('mat', file=file)

    raise ValueError("Unexpected type of file " + file)

def from_files(files: List[str]) -> ImageStream:
    return merge([from_file(file) for file in files])

def from_folder(path: str) -> ImageStream:
    file_names = search_numbered_files_in_folder(
        path,
        extensions=supported_file_types,
        number_match_group=1)
    return from_files([path + e for e in file_names])

def from_file_or_folder(path: str) -> ImageStream:
    if os.path.isfile(path):  # 是文件
        return from_file(path)
    elif os.path.isdir(path):  # 是文件夹
        return from_folder(path)
    return None

# Construct with a Matlab data file.
# The shape of the array should be (number_of_frames, width, height). If your frame id is on the last axis instead of the first, use the option transpose=[2, 0, 1].
def from_mat_file(
        file: str,
        array_name: str,
        transpose: Optional[List[int]]=None,
        mean_axis: Optional[int]=None,  # 如果为一个整数，则在转置前先在某个轴取平均
        print_keys: bool=False,
        print_shape: bool=False  # 转置（如果有）之后的数组尺寸，用于检查
    ) -> ImageStream:
    stream = from_file(file)

    if print_keys or print_shape:
        try:
            with h5py.File(file, 'r') as f:
                if print_keys:
                    print(list(f.keys()))
                array = f[array_name]
                if not mean_axis is None:
                    array = np.mean(array, axis=mean_axis)
                if not transpose is None:
                    array = np.transpose(array, transpose)
                if print_shape:
                    print('shape =', array.shape)
                stream.length = array.shape[0]
                stream.image_shape = array.shape[1:]
        except OSError:  # mat version may < 7.3
            data = loadmat(file)
            if print_keys:
                print(list(data.keys()))
            array = data[array_name]
            if not mean_axis is None:
                array = np.mean(array, axis=mean_axis)
            if not transpose is None:
                array = np.transpose(array, transpose)
            if print_shape:
                print('shape =', array.shape)
            stream.length = array.shape[0]
            stream.image_shape = array.shape[1:]

    def pre_process(data):
        data = data[array_name][:]
        if not mean_axis is None:
            data = np.mean(data, axis=mean_axis)
        if not transpose is None:
            data = np.transpose(data, transpose)
        return data
    stream.pre_process = pre_process
    
    return stream

def from_iterator(iterator: Iterator[NDArray[Union[np.int32, np.int64, np.float32, np.float64]]]) -> ImageStream:
    stream = ImageStream('iterator')
    stream.iterator = iterator
    return stream
