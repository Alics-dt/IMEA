import pandas as pd
import pyedflib
import numpy as np
import os

label_mapping = {
    'null': 0,  # No Event
    'spsw': 0,  # Spike/Sharp and Wave
    'gped': 0,  # Generalized Periodic Epileptiform Discharges
    'pled': 0,  # Periodic Lateralized Epileptiform Discharges
    'eybl': 0,  # Eye Blink
    'artf': 0,  # Artifacts (All)
    'bckg': 0,  # Background
    'seiz': 1,  # Seizure
    'fnsz': 1,  # Focal Non-Specific Seizure
    'gnsz': 1,  # Generalized Non-Specific Seizure
    'spsz': 1,  # Simple Partial Seizure
    'cpsz': 1,  # Complex Partial Seizure
    'absz': 1,  # Absence Seizure
    'tnsz': 1,  # Tonic Seizure
    'cnsz': 1,  # Clonic Seizure
    'tcsz': 1,  # Tonic Clonic Seizure
    'atsz': 1,  # Atonic Seizure
    'mysz': 1,  # Myoclonic Seizure
    'nesz': 0,  # Non-Epileptic Seizure (不属于真正的癫痫发作)
    'intr': 0,  # Interesting Patterns
    'slow': 0,  # Slowing
    'eyem': 0,  # Eye Movement Artifact
    'chew': 0,  # Chewing Artifact
    'shiv': 0,  # Shivering Artifact
    'musc': 0,  # Muscle Artifact
    'elpp': 0,  # Electrode Pop Artifact
    'elst': 0,  # Electrostatic Artifact
    'calb': 0,  # Calibration Artifact
    'hphs': 0,  # Hypnagogic Hypersynchrony
    'trip': 0  # Triphasic Wave
}

CHANNEL_LABELS = [
    'FP1-F7', 'F7-T3', 'T3-T5', 'T5-O1', 'FP2-F8', 'F8-T4', 'T4-T6', 'T6-O2',
    'A1-T3', 'T3-C3', 'C3-Cz', 'Cz-C4', 'C4-T4', 'T4-A2', 'FP1-F3', 'F3-C3',
    'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2'
]


def label_to_label(df, csv_file_path, df_eeg, duration, sampling_rate=250):
    max_time = int(duration * sampling_rate)
    # 直接生成 n 行 22 列的数组
    channel_labels = np.zeros((max_time, 22), dtype=int)

    seizure_detected = False
    for _, row in df.iterrows():
        if row['label'] in label_mapping and label_mapping[row['label']] == 1:
            start_time = int(row['start_time'] * sampling_rate)
            stop_time = int(row['stop_time'] * sampling_rate)

            # if (stop_time - start_time) < 30 * sampling_rate:
            #     print("数据时间太短不要了")
            #     continue

            if row['channel'] in CHANNEL_LABELS:
                channel_idx = CHANNEL_LABELS.index(row['channel'])
                # 直接填充 n 行 22 列的数组
                channel_labels[start_time:stop_time, channel_idx] = 1
                seizure_detected = True

    if seizure_detected:
        label_file_path = os.path.join(r'/Users/jiangtinghao/Downloads/Data/tuh_eeg_seizure/labeltuh',
                                       os.path.splitext(os.path.basename(csv_file_path))[0] + '_labels.csv')
        pd.DataFrame(channel_labels).to_csv(label_file_path, index=False, header=False)
        print(f"标签保存到: {label_file_path}")

        eeg_path = os.path.join(r'/Users/jiangtinghao/Downloads/Data/tuh_eeg_seizure/labeltuh',
                                os.path.splitext(os.path.basename(csv_file_path))[0] + '_eeg.csv')
        df_eeg.to_csv(eeg_path, index=False)
        print(f"EEG数据保存到: {eeg_path}")
    else:
        print("这个文件数据全为0", csv_file_path)


def process_edf_csv(edf_file_path, csv_file_path):
    raw_edf = pyedflib.EdfReader(edf_file_path)
    if raw_edf.getSampleFrequency(0) != 250:
        print(f"跳过 {edf_file_path}：采样率不符合要求")
        return

    data = {label: raw_edf.readSignal(i) for i, label in enumerate(raw_edf.getSignalLabels())}
    bipolar_data = {
        label: data[ch1] - data[ch2]
        for label, (ch1, ch2) in zip(CHANNEL_LABELS, zip(data.keys(), list(data.keys())[1:])) if
        ch1 in data and ch2 in data
    }

    df_eeg = pd.DataFrame(bipolar_data)
    df = pd.read_csv(csv_file_path, skiprows=5)
    label_to_label(df, csv_file_path, df_eeg, raw_edf.file_duration)


def traverse_directory(root_dir):
    print(f"开始遍历: {root_dir}")

    for root, dirs, files in os.walk(root_dir):

        print(f"当前目录: {root}")
        print(f"子目录: {dirs}")
        print(f"文件: {files}")

        # 检查文件列表并确保没有空格或隐藏字符
        for f in files:
            print(f"检查文件: {f}")

        # 过滤 .edf 和 .csv 文件，统一将扩展名转换为小写
        edf_files = [f for f in files if f.lower().endswith('.edf')]
        csv_files = [f for f in files if f.lower().endswith('.csv')]

        # 输出找到的文件
        print(f"EDF 文件: {edf_files}")
        print(f"CSV 文件: {csv_files}")

        # 匹配相同文件名的 .edf 和 .csv 文件
        for edf_file in edf_files:
            csv_file = os.path.splitext(edf_file)[0] + '.csv'
            if csv_file in csv_files:
                print(f"匹配文件: {edf_file} <--> {csv_file}")
                process_edf_csv(os.path.join(root, edf_file), os.path.join(root, csv_file))
            else:
                print(f"未找到匹配的 CSV 文件: {csv_file}")

if __name__ == "__main__":
    traverse_directory("/Users/jiangtinghao/Downloads/Data/tuh_eeg_seizure/v2.0.3/edf/train")
