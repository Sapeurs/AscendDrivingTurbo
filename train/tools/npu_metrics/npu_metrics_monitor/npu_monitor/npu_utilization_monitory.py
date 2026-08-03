#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import re
import os
from datetime import datetime
import argparse
import sys
import time
import subprocess
import requests
import socket
import json
import logging

logging.basicConfig(format='%(asctime)s [%(levelname)s][%(filename)s:%(lineno)d] %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S', level=logging.INFO)

def get_server_info():
    # hostname example: cfe0cca47-0e9e-4b92-acf6-151e9805492b-o6-c468e2f7-worker-2-k66xh
    hostname = socket.gethostname()
    app_id = hostname[:36]
    instance_id = hostname[40:48]
    device_id = hostname[-5:]
    return app_id, instance_id, device_id

def get_local_ip():
    hostname = socket.gethostname()
    return socket.gethostbyname(hostname)

def get_device_info_by_ranktable(rank_table, deploy_type):
    if os.path.isfile(rank_table) is False:
        logging.warning(f"can not find rank_table {rank_table}, try to use /user/config/rank_table.json")
        rank_table = "/user/config/rank_table.json"
    if os.path.isfile(rank_table) is False:
        raise Exception(f"can not find rank_table {rank_table}")

    with open(rank_table, "r", encoding="utf-8") as f:
        ranktable = json.load(f)

    local_ip = get_local_ip()

    if deploy_type == "pd_split":
        # 大EP PD分离场景
        # group id 0 indicates coordinator
        # group id 1 indicates controller
        # group id 2~2+p_instance_num-1 indicates prefill node
        # group id 2+p_instance_num~2+p_instance_num+d_instance_num-1 indicates decode node
        p_instance_num = 2
        d_instance_num = 1
        for server_group in ranktable['server_group_list']:
            for server in server_group['server_list']:
                if server['server_ip'] == local_ip:
                    outside_ip = server['server_id']

                    group_id = int(server_group['group_id'])
                    if group_id == 0:
                        device_type = 'coordinator'
                    elif group_id == 1:
                        device_type = 'controller'
                    elif 2 <= group_id and group_id < 2 + p_instance_num:
                        device_type = 'prefill'
                    elif 2 + p_instance_num <= group_id and group_id < 2 + p_instance_num + d_instance_num:
                        device_type = 'decode'
                    else:
                        raise Exception(f"parse global_ranktable failed, invalid group_id {group_id}")

                    return outside_ip, device_type
    else:
        device_type = "common"
        # 工行环境存在2种形态的rank_table，兼容处理
        if 'server_group_list' in ranktable:
            for server_group in ranktable['server_group_list']:
                for server in server_group['server_list']:
                    if server['server_ip'] == local_ip:
                        outside_ip = server['server_id']
                        return outside_ip, device_type
        elif 'server_list' in ranktable:
            for server in ranktable['server_list']:
                if 'server_ip' in server:
                    ip = server['server_ip']
                elif 'container_ip' in server:
                    ip = server['container_ip']
                else:
                    outside_ip = server['server_id']
                    return outside_ip, device_type

                if ip == local_ip:
                    outside_ip = server['server_id']
                    return outside_ip, device_type

        raise Exception(f"parse global_ranktable failed, can not find {local_ip}")

class NpuUtilizationMonitor():
    def __init__(self, app_id, instance_id, device_id, ip, max_card_num, device_type, db_url, upload_period=60):
        self.app_id = app_id
        self.instance_id = instance_id
        self.device_id = device_id
        self.device_type = device_type
        self.max_card_num = max_card_num
        self.ip = ip
        self.db_url = db_url
        self.upload_period = upload_period
        logging.info(f"NpuUtilizationMonitor init, app_id: {self.app_id}, instance_id: {self.instance_id}, "
             f"device_id: {self.device_id}, device_type: {self.device_type}, max_card_num: {self.max_card_num}, "
             f"ip: {self.ip}, db_url: {self.db_url}, upload_period: {self.upload_period}")

    def get_device_utilization(self):
        result = subprocess.run(["./dcmi_get_device_utilization"], capture_output=True, text=True)
        if result.returncode != 0:
            raise Exception("dcmi_get_device_utilization failed, errcode: %d, msg: %s %s",
                            result.returncode, result.stdout, result.stderr)

        device_utilization_list = []
        for line in result.stdout.splitlines():
            pattern = r'card_id\[(?P<card_id>\d+)\] device_id\[(?P<device_id>\d+)\] npu_rate\[(?P<npu_rate>\d+)\] ' \
                    r'aicore_rate\[(?P<aicore_rate>\d+)\] hbm_bandwidth_rate\[(?P<hbm_bandwidth_rate>\d+)\]'
            match = re.match(pattern, line)
            if not match:
                logging.error("parse device utilization failed, line: ", line)
                return None

            device_utilization = {}
            device_utilization['card_id'] = match.group('card_id')
            device_utilization['device_id'] = match.group('device_id')
            device_utilization['npu_rate'] = match.group('npu_rate')
            device_utilization['aicore_rate'] = match.group('aicore_rate')
            device_utilization['hbm_bandwidth_rate'] = match.group('hbm_bandwidth_rate')
            device_utilization_list.append(device_utilization)

        return device_utilization_list

    def calc_post_info(self, device_utilization_history):
        card_info_list = []
        for _ in range(self.max_card_num):
            card_info = {'npu_rate_sum': 0, 'aicore_rate_sum': 0, 'hbm_bandwidth_rate_sum': 0, 'collect_count': 0,
                        'npu_rate_max': 0, 'aicore_rate_max': 0, 'hbm_bandwidth_rate_max': 0}
            card_info_list.append(card_info)

        for device_utilization_list in device_utilization_history:
            for device_utilization in device_utilization_list:
                logging.debug(f"device_utilization: {device_utilization}")
                card_id = int(device_utilization['card_id'])
                card_info_list[card_id]['collect_count'] = card_info_list[card_id]['collect_count'] + 1

                npu_rate = int(device_utilization['npu_rate'])
                card_info_list[card_id]['npu_rate_sum'] = card_info_list[card_id]['npu_rate_sum'] + npu_rate
                if npu_rate > card_info_list[card_id]['npu_rate_max']:
                    card_info_list[card_id]['npu_rate_max'] = npu_rate

                aicore_rate = int(device_utilization['aicore_rate'])
                card_info_list[card_id]['aicore_rate_sum'] = card_info_list[card_id]['aicore_rate_sum'] + aicore_rate
                if aicore_rate > card_info_list[card_id]['aicore_rate_max']:
                    card_info_list[card_id]['aicore_rate_max'] = aicore_rate

                hbm_bandwidth_rate = int(device_utilization['hbm_bandwidth_rate'])
                card_info_list[card_id]['hbm_bandwidth_rate_sum'] = card_info_list[card_id]['hbm_bandwidth_rate_sum'] \
                    + hbm_bandwidth_rate
                if hbm_bandwidth_rate > card_info_list[card_id]['hbm_bandwidth_rate_max']:
                    card_info_list[card_id]['hbm_bandwidth_rate_max'] = hbm_bandwidth_rate

        post_info_list = []
        for i in range(self.max_card_num):
            card_info = card_info_list[i]
            logging.debug(f"card_id: {i}, card_info: {card_info}")
            post_info = {}
            if card_info['collect_count'] == 0:
                post_info_list.append(post_info)
                continue

            npu_rate_avg = card_info['npu_rate_sum'] / card_info['collect_count']
            post_info['npu_rate_avg'] = round(npu_rate_avg, 1)
            post_info['npu_rate_max'] = card_info['npu_rate_max']

            aicore_rate_avg = card_info['aicore_rate_sum'] / card_info['collect_count']
            post_info['aicore_rate_avg'] = round(aicore_rate_avg, 1)
            post_info['aicore_rate_max'] = card_info['aicore_rate_max']

            hbm_bandwidth_rate_avg = card_info['hbm_bandwidth_rate_sum'] / card_info['collect_count']
            post_info['hbm_bandwidth_rate_avg'] = round(hbm_bandwidth_rate_avg, 1)
            post_info['hbm_bandwidth_rate_max'] = card_info['hbm_bandwidth_rate_max']

            post_info_list.append(post_info)
        return post_info_list

    def write_info_to_db(self, post_info_list):
        table_name = "npu_utilization"
        now = datetime.now()
        day_of_week = now.weekday() + 1
        hour = now.hour

        for card_id, post_info in enumerate(post_info_list):
            if (len(post_info)) == 0:
                continue

            tag_str = f"{table_name},SERVICE_APPID={self.app_id},INSTANCEID={self.instance_id}," \
                    f"DEVICEID={self.device_id},IP={self.ip},IP_CARD={card_id},DEVICETYPE={self.device_type}," \
                    f"DAY_OF_WEEK={day_of_week},HOUR={hour}"
            field_str = ""
            for key, value in post_info.items():
                field_str = f"{field_str}{key.upper()}={str(value)},"
            field_str = field_str[:-1]  # 去除最后逗号

            send_string = f"{tag_str} {field_str}"
            logging.info(f"update info, send_string: {send_string}")

            if self.db_url is not None:
                response = requests.post(self.db_url, data=send_string)
                if response.status_code != 204:
                    logging.error(f"update info to {self.db_url} failed, status_code: {response.status_code},"
                                f"response.headers:{response.headers}, response.text: {response.text}")

    def run_loop(self):
        device_utilization_history = []
        last_time = time.time()
        while(1):
            device_utilizations_list = self.get_device_utilization()
            if device_utilizations_list is not None:
                device_utilization_history.append(device_utilizations_list)
            else:
                logging.error("get_device_utilization failed")

            time_now = time.time()
            if time_now - last_time >= self.upload_period:
                if len(device_utilization_history) == 0:
                    logging.error("device_utilization_history empty, do not post")
                else:
                    post_info_list = self.calc_post_info(device_utilization_history)
                    self.write_info_to_db(post_info_list)
                    device_utilization_history = []

                last_time = time_now

            time.sleep(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank_table', type=str, default=None, help='rank table path, default is None')
    parser.add_argument('--deploy_type', type=str, default='common',
        help='default is common, if pd split, should use --deploy_type pd_split')
    parser.add_argument('--upload_period', type=int, default=60, help='upload period, default is 60')
    parser.add_argument('--db_url', type=str, default=None, help='db_url, default is None, only print')

    args = parser.parse_args()

    app_id, instance_id, device_id = get_server_info()

    if args.rank_table is not None:
        outside_ip, device_type = get_device_info_by_ranktable(args.rank_table, args.deploy_type)
    else:
        outside_ip, device_type = "", "common"

    if device_type == "coordinator" or device_type == "controller":
        logging.info(f"device_type {device_type} do not use npu,do not need start npu monitor")
        sys.exit(0)

    max_card_num = 8

    monitor = NpuUtilizationMonitor(app_id, instance_id, device_id, outside_ip, max_card_num, device_type, args.db_url,
        args.upload_period)
    monitor.run_loop()