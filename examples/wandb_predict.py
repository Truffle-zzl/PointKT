import os
import argparse
import json
import copy
import torch
import pandas as pd

from pykt.models import evaluate,evaluate_question,load_model
from pykt.datasets import init_test_datasets

device = "cpu" if not torch.cuda.is_available() else "cuda"
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:2'

with open("../configs/wandb.json") as fin:
    wandb_config = json.load(fin)

def main(params):
    if params['use_wandb'] ==1:
        import wandb
        os.environ['WANDB_API_KEY'] = wandb_config["api_key"]
        wandb.init(project="wandb_predict")

    save_dir, batch_size, fusion_type = params["save_dir"], params["bz"], params["fusion_type"].split(",")

    with open(os.path.join(save_dir, "config.json")) as fin:
        config = json.load(fin)
        model_config = copy.deepcopy(config["model_config"])
        for remove_item in ['use_wandb','learning_rate','add_uuid','l2']:
            if remove_item in model_config:
                del model_config[remove_item]    
        trained_params = config["params"]
        fold = trained_params["fold"]
        model_name, dataset_name, emb_type = trained_params["model_name"], trained_params["dataset_name"], trained_params["emb_type"]
        if model_name in ["saint", "sakt", "atdkt"]:
            train_config = config["train_config"]
            seq_len = train_config["seq_len"]
            model_config["seq_len"] = seq_len   

    with open("../configs/data_config.json") as fin:
        curconfig = copy.deepcopy(json.load(fin))
        data_config = curconfig[dataset_name]
        data_config["dataset_name"] = dataset_name
        if model_name in ["dkt_forget", "bakt_time"]:
            data_config["num_rgap"] = config["data_config"]["num_rgap"]
            data_config["num_sgap"] = config["data_config"]["num_sgap"]
            data_config["num_pcount"] = config["data_config"]["num_pcount"]
        elif model_name == "lpkt":
            data_config["num_at"] = config["data_config"]["num_at"]
            data_config["num_it"] = config["data_config"]["num_it"]    
    if model_name not in ["dimkt"]:        
        test_loader, test_window_loader, test_question_loader, test_question_window_loader = init_test_datasets(data_config, model_name, batch_size)
        # test_loader = init_test_datasets(data_config, model_name, batch_size)

    else:
        diff_level = trained_params["difficult_levels"]
        test_loader, test_window_loader, test_question_loader, test_question_window_loader = init_test_datasets(data_config, model_name, batch_size, diff_level=diff_level)

    print(f"Start predicting model: {model_name}, embtype: {emb_type}, save_dir: {save_dir}, dataset_name: {dataset_name}")
    print(f"model_config: {model_config}")
    print(f"data_config: {data_config}")

    model = load_model(model_name, model_config, data_config, emb_type, save_dir)

    save_test_path = os.path.join(save_dir, model.emb_type+"_test_predictions.txt")

    if model.model_name == "rkt":
        dpath = data_config["dpath"]
        dataset_name = dpath.split("/")[-1]
        tmp_folds = set(data_config["folds"]) - {fold}
        folds_str = "_" + "_".join([str(_) for _ in tmp_folds])
        rel = None
        if dataset_name in ["algebra2005", "bridge2algebra2006"]:
            fname = "phi_dict" + folds_str + ".pkl"
            rel = pd.read_pickle(os.path.join(dpath, fname))
        else:
            fname = "phi_array" + folds_str + ".pkl" 
            rel = pd.read_pickle(os.path.join(dpath, fname))                

    if model.model_name == "rkt":
        testauc, testacc = evaluate(model, test_loader, model_name, rel, save_path=save_test_path)
    else:
        testauc, testacc = evaluate(model, test_loader, model_name, save_path=save_test_path)
    print(f"testauc: {testauc}, testacc: {testacc}")

    window_testauc, window_testacc = -1, -1
    save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
    if model.model_name == "rkt":
        window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, rel, save_path=save_test_window_path)
    else:
        window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, save_path=save_test_window_path)
    print(f"testauc: {testauc}, testacc: {testacc}, window_testauc: {window_testauc}, window_testacc: {window_testacc}")

    # question_testauc, question_testacc = -1, -1
    # question_window_testauc, question_window_testacc = -1, -1
  
    dres = {
        "testauc": testauc, "testacc": testacc, "window_testauc": window_testauc, "window_testacc": window_testacc,
    }  

    q_testaucs, q_testaccs = -1,-1
    qw_testaucs, qw_testaccs = -1,-1
    if "test_question_file" in data_config and not test_question_loader is None:
        save_test_question_path = os.path.join(save_dir, model.emb_type+"_test_question_predictions.txt")
        q_testaucs, q_testaccs = evaluate_question(model, test_question_loader, model_name, fusion_type, save_test_question_path)
        for key in q_testaucs:
            dres["oriauc"+key] = q_testaucs[key]
        for key in q_testaccs:
            dres["oriacc"+key] = q_testaccs[key]
        # print("*"*100)
            
    if "test_question_window_file" in data_config and not test_question_window_loader is None:
        save_test_question_window_path = os.path.join(save_dir, model.emb_type+"_test_question_window_predictions.txt")
        qw_testaucs, qw_testaccs = evaluate_question(model, test_question_window_loader, model_name, fusion_type, save_test_question_window_path)
        for key in qw_testaucs:
            dres["windowauc"+key] = qw_testaucs[key]
        for key in qw_testaccs:
            dres["windowacc"+key] = qw_testaccs[key]
        # print("*"*100)

        
    # print(f"testauc: {testauc}, testacc: {testacc}, window_testauc: {window_testauc}, window_testacc: {window_testacc}")
    # print(f"question_testauc: {question_testauc}, question_testacc: {question_testacc}, question_window_testauc: {question_window_testauc}, question_window_testacc: {question_window_testacc}")
    
    print(dres)
    raw_config = json.load(open(os.path.join(save_dir,"config.json")))
    dres.update(raw_config['params'])

    if params['use_wandb'] ==1:
        wandb.log(dres)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bz", type=int, default=128)
    parser.add_argument("--save_dir", type=str, default="")
    parser.add_argument("--fusion_type", type=str, default="early_fusion,late_fusion")
    parser.add_argument("--use_wandb", type=int, default=0)

    args = parser.parse_args()
    print(args)
    params = vars(args)
    main(params)


# # #  这是新的测试代码(zymath4)
# # import os
# # import argparse
# # import json
# # import copy
# # import torch
# # import pandas as pd

# # from pykt.models import evaluate,evaluate_question,load_model
# # from pykt.datasets import init_test_datasets

# # device = "cpu" if not torch.cuda.is_available() else "cuda"
# # os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:2'

# # with open("../configs/wandb.json") as fin:
# #     wandb_config = json.load(fin)

# # def main(params):
# #     if params['use_wandb'] ==1:
# #         import wandb
# #         os.environ['WANDB_API_KEY'] = wandb_config["api_key"]
# #         wandb.init(project="wandb_predict")

# #     save_dir, batch_size, fusion_type = params["save_dir"], params["bz"], params["fusion_type"].split(",")

# #     with open(os.path.join(save_dir, "config.json")) as fin:
# #         config = json.load(fin)
# #         model_config = copy.deepcopy(config["model_config"])
# #         for remove_item in ['use_wandb','learning_rate','add_uuid','l2']:
# #             if remove_item in model_config:
# #                 del model_config[remove_item]    
# #         trained_params = config["params"]
# #         fold = trained_params["fold"]
# #         model_name, dataset_name, emb_type = trained_params["model_name"], trained_params["dataset_name"], trained_params["emb_type"]
# #         if model_name in ["saint", "sakt", "atdkt"]:
# #             train_config = config["train_config"]
# #             seq_len = train_config["seq_len"]
# #             model_config["seq_len"] = seq_len   

# #     with open("../configs/data_config.json") as fin:
# #         curconfig = copy.deepcopy(json.load(fin))
# #         data_config = curconfig[dataset_name]
# #         data_config["dataset_name"] = dataset_name
# #         if model_name in ["dkt_forget", "bakt_time"]:
# #             data_config["num_rgap"] = config["data_config"]["num_rgap"]
# #             data_config["num_sgap"] = config["data_config"]["num_sgap"]
# #             data_config["num_pcount"] = config["data_config"]["num_pcount"]
# #         elif model_name == "lpkt":
# #             data_config["num_at"] = config["data_config"]["num_at"]
# #             data_config["num_it"] = config["data_config"]["num_it"]    
# #     if model_name not in ["dimkt"]:        
# #         # test_loader, test_window_loader, test_question_loader, test_question_window_loader = init_test_datasets(data_config, model_name, batch_size)
# #         test_loader = init_test_datasets(data_config, model_name, batch_size)

# #     else:
# #         diff_level = trained_params["difficult_levels"]
# #         test_loader, test_window_loader, test_question_loader, test_question_window_loader = init_test_datasets(data_config, model_name, batch_size, diff_level=diff_level)

# #     print(f"Start predicting model: {model_name}, embtype: {emb_type}, save_dir: {save_dir}, dataset_name: {dataset_name}")
# #     print(f"model_config: {model_config}")
# #     print(f"data_config: {data_config}")

# #     model = load_model(model_name, model_config, data_config, emb_type, save_dir)

# #     save_test_path = os.path.join(save_dir, model.emb_type+"_test_predictions.txt")

# #     if model.model_name == "rkt":
# #         dpath = data_config["dpath"]
# #         dataset_name = dpath.split("/")[-1]
# #         tmp_folds = set(data_config["folds"]) - {fold}
# #         folds_str = "_" + "_".join([str(_) for _ in tmp_folds])
# #         rel = None
# #         if dataset_name in ["algebra2005", "bridge2algebra2006"]:
# #             fname = "phi_dict" + folds_str + ".pkl"
# #             rel = pd.read_pickle(os.path.join(dpath, fname))
# #         else:
# #             fname = "phi_array" + folds_str + ".pkl" 
# #             rel = pd.read_pickle(os.path.join(dpath, fname))                

# #     if model.model_name == "rkt":
# #         testauc, testacc = evaluate(model, test_loader, model_name, rel, save_test_path)
# #     else:
# #         testauc, testacc = evaluate(model, test_loader, model_name, save_test_path)
# #     print(f"testauc: {testauc}, testacc: {testacc}")

# #     # window_testauc, window_testacc = -1, -1
# #     # save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
# #     # if model.model_name == "rkt":
# #     #     window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, rel, save_test_window_path)
# #     # else:
# #     #     window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, save_test_window_path)
# #     # print(f"testauc: {testauc}, testacc: {testacc}, window_testauc: {window_testauc}, window_testacc: {window_testacc}")

# #     # # question_testauc, question_testacc = -1, -1
# #     # # question_window_testauc, question_window_testacc = -1, -1
  
# #     # dres = {
# #     #     "testauc": testauc, "testacc": testacc, "window_testauc": window_testauc, "window_testacc": window_testacc,
# #     # }  

# #     # q_testaucs, q_testaccs = -1,-1
# #     # qw_testaucs, qw_testaccs = -1,-1
# #     # if "test_question_file" in data_config and not test_question_loader is None:
# #     #     save_test_question_path = os.path.join(save_dir, model.emb_type+"_test_question_predictions.txt")
# #     #     q_testaucs, q_testaccs = evaluate_question(model, test_question_loader, model_name, fusion_type, save_test_question_path)
# #     #     for key in q_testaucs:
# #     #         dres["oriauc"+key] = q_testaucs[key]
# #     #     for key in q_testaccs:
# #     #         dres["oriacc"+key] = q_testaccs[key]
# #     #     # print("*"*100)
            
# #     # if "test_question_window_file" in data_config and not test_question_window_loader is None:
# #     #     save_test_question_window_path = os.path.join(save_dir, model.emb_type+"_test_question_window_predictions.txt")
# #     #     qw_testaucs, qw_testaccs = evaluate_question(model, test_question_window_loader, model_name, fusion_type, save_test_question_window_path)
# #     #     for key in qw_testaucs:
# #     #         dres["windowauc"+key] = qw_testaucs[key]
# #     #     for key in qw_testaccs:
# #     #         dres["windowacc"+key] = qw_testaccs[key]
# #     #     # print("*"*100)

        
# #     # # print(f"testauc: {testauc}, testacc: {testacc}, window_testauc: {window_testauc}, window_testacc: {window_testacc}")
# #     # # print(f"question_testauc: {question_testauc}, question_testacc: {question_testacc}, question_window_testauc: {question_window_testauc}, question_window_testacc: {question_window_testacc}")
    
# #     # print(dres)
# #     # raw_config = json.load(open(os.path.join(save_dir,"config.json")))
# #     # dres.update(raw_config['params'])

# #     # if params['use_wandb'] ==1:
# #     #     wandb.log(dres)

# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--bz", type=int, default=1)
# #     parser.add_argument("--save_dir", type=str, default="/home/hzw/HZW/pykt-toolkit-main/examples/models/akt_tiaocan_zymath4/akt_tiaocan_zymath4_42_0_0.1_64_256_4_4_0.001_1_1_0256fac4-c3c2-4762-992f-93d957aff847")
# #     parser.add_argument("--fusion_type", type=str, default="early_fusion,late_fusion")
# #     parser.add_argument("--use_wandb", type=int, default=0)

# #     args = parser.parse_args()
# #     print(args)
# #     params = vars(args)
# #     main(params)



# import os
# import argparse
# import json
# import copy
# import torch
# import pandas as pd
# import pickle
# import numpy as np


# from pykt.models import evaluate,evaluate_question,load_model
# from pykt.datasets import init_test_datasets

# device = "cpu" if not torch.cuda.is_available() else "cuda"
# os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:2'

# with open("../configs/wandb.json") as fin:
#     wandb_config = json.load(fin)



# # 统计学生答题数量区间
# def count_interval(df):

#     # 初始化字典用于存储不同区间的答题数量
#     res_count_groups = {
#         "[0,200]": [],
#         "(200,300]": [],
#         "(300,400]": [],
#         "(400,500]": [],
#         "(500,1000]": [],
#         "(1000,∞)": []
#     }

#     for index, row in df.iterrows():
#         uid = row['uid']
#         responses = row['responses']
        
#         # 根据逗号分隔responses，并计算字符数
#         response_list = responses.split(',')
#         count = len(response_list)
        
#         # 根据序列长度将uid分组
#         if 0 <= count <= 200:
#             res_count_groups["[0,200]"].append(uid)
#         elif 200 < count <= 300:
#             res_count_groups["(200,300]"].append(uid)
#         elif 300 < count <= 400:
#             res_count_groups["(300,400]"].append(uid)
#         elif 400 < count <= 500:
#             res_count_groups["(400,500]"].append(uid)
#         elif 500 < count <= 1000:
#             res_count_groups["(500,1000]"].append(uid)
#         else:
#             res_count_groups["(1000,∞)"].append(uid)

#     return res_count_groups

# def calculate_average(results):
#     # 初始化一个字典来存储每个区间对应的值的总和和计数
#     interval_sum = {}
#     interval_count = {}
    
#     # 遍历每次evaluate的结果
#     for evaluation_results in results:
#         for evaluation_result in evaluation_results:
#             interval, value = evaluation_result
#             if value is not None:
#                 if interval in interval_sum:
#                     interval_sum[interval] += value
#                     interval_count[interval] += 1
#                 else:
#                     interval_sum[interval] = value
#                     interval_count[interval] = 1
    
#     # 计算每个区间的平均值
#     averages = {}
#     for interval, total_sum in interval_sum.items():
#         count = interval_count[interval]
#         if not isinstance(total_sum,list):
#             averages[interval] = total_sum / count
#         else:
#             print(f"Do NOT have value in {interval}")
#             continue
#     return averages


# def main(params):
#     if params['use_wandb'] ==1:
#         import wandb
#         os.environ['WANDB_API_KEY'] = wandb_config["api_key"]
#         wandb.init(project="wandb_predict")

#     dir_path, batch_size, fusion_type = params["save_dir"].split(","), params["bz"], params["fusion_type"].split(",")

#     testauc_interval=[]
#     testacc_interval=[]
#     window_testauc_interval=[]
#     window_testacc_interval=[]
#     dres_interval_auc=[]
#     dres_interval_acc=[]

#     for save_dir in dir_path:
#         with open(os.path.join(save_dir, "config.json")) as fin:
#             config = json.load(fin)
#             model_config = copy.deepcopy(config["model_config"])
#             for remove_item in ['use_wandb','learning_rate','add_uuid','l2']:
#                 if remove_item in model_config:
#                     del model_config[remove_item]    
#             trained_params = config["params"] # 训练好的超参数
#             fold = trained_params["fold"]
#             model_name, dataset_name, emb_type = trained_params["model_name"], trained_params["dataset_name"], trained_params["emb_type"]
#             if model_name in ["saint", "sakt", "atdkt","slhakt"]:
#                 train_config = config["train_config"]
#                 seq_len = train_config["seq_len"]
#                 model_config["seq_len"] = seq_len

#         with open("../configs/data_config.json") as fin:
#             curconfig = copy.deepcopy(json.load(fin))
#             data_config = curconfig[dataset_name]
#             data_config["dataset_name"] = dataset_name
#             if model_name in ["dkt_forget", "bakt_time"]:
#                 data_config["num_rgap"] = config["data_config"]["num_rgap"]
#                 data_config["num_sgap"] = config["data_config"]["num_sgap"]
#                 data_config["num_pcount"] = config["data_config"]["num_pcount"]
#             elif model_name == "lpkt":
#                 data_config["num_at"] = config["data_config"]["num_at"]
#                 data_config["num_it"] = config["data_config"]["num_it"]    
#         if model_name not in ["dimkt"]:        
#             test_loader, test_window_loader, test_question_loader, test_question_window_loader = init_test_datasets(data_config, model_name, batch_size)
#         else:
#             diff_level = trained_params["difficult_levels"]
#             test_loader, test_window_loader, test_question_loader, test_question_window_loader = init_test_datasets(data_config, model_name, batch_size, diff_level=diff_level)

#         print(f"Start predicting model: {model_name}, embtype: {emb_type}, save_dir: {save_dir}, dataset_name: {dataset_name}")
#         print(f"model_config: {model_config}")
#         print(f"data_config: {data_config}")

#         model = load_model(model_name, model_config, data_config, emb_type, save_dir)

#         # 跑完测试后，会把结果存放到权重的路径下
#         save_test_path = os.path.join(save_dir, model.emb_type+"_test_predictions.txt")

#         if model.model_name in  ["rkt", "rkta","rkt_nf","rkta_nf"]:
#             dpath = data_config["dpath"]
#             dataset_name = dpath.split("/")[-1]
#             tmp_folds = set(data_config["folds"]) - {fold}
#             folds_str = "_" + "_".join([str(_) for _ in tmp_folds])
#             rel = None
#             if dataset_name in ["algebra2005", "bridge2algebra2006"]:
#                 fname = "phi_dict" + folds_str + ".pkl"
#                 rel = pd.read_pickle(os.path.join(dpath, fname))
#             else:
#                 fname = "phi_array" + folds_str + ".pkl" 
#                 rel = pd.read_pickle(os.path.join(dpath, fname))                

#         window_testauc, window_testacc = -1, -1
#         testauc, testacc = -1,-1

#         if model.model_name in ["rekt","rekt500"]:
#             with open('question_to_question.pkl', 'rb') as file:
#                 question_to_question = pickle.load(file)

#         if model.model_name in ["rkt", "rkta","rkt_nf","rkta_nf"]:
#             if params["interval_test"] ==0:
#                 testauc, testacc = evaluate(model, test_loader, model_name, rel, save_test_path)
#                 print(f"testauc: {testauc}, testacc: {testacc}")
#                 save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
#                 window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, rel, save_test_window_path)
#             else:
#                 # 从data_config中读取测试数据文件路径
#                 test_file_path = os.path.join(data_config["dpath"], data_config["test_original_file"])
#                 # 读取测试文件
#                 df = pd.read_csv(test_file_path)
#                 # 统计测试文件中，不同区间的学生uid，存储为dict("区间值":uid)
#                 interval_test = count_interval(df)
#                 testauc, testacc = evaluate(model, test_loader, model_name, rel, save_test_path, interval_test=interval_test)
#                 print(f"testauc: {testauc}, testacc: {testacc}")
#                 save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
#                 window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, rel, save_test_window_path, interval_test=interval_test)
#         elif model.model_name in ["rekt","rekt500"]:
#             if params["interval_test"] ==0:
#                 testauc, testacc = evaluate(model, test_loader, model_name, save_test_path,question_to_question)
#                 print(f"testauc: {testauc}, testacc: {testacc}")
#                 save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
#                 window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, save_path=save_test_window_path,question_to_question=question_to_question)
#             else:
#                 # 从data_config中读取测试数据文件路径
#                 test_file_path = os.path.join(data_config["dpath"], data_config["test_original_file"])
#                 # 读取测试文件
#                 df = pd.read_csv(test_file_path)
#                 # 统计测试文件中，不同区间的学生uid，存储为dict("区间值":uid)
#                 interval_test = count_interval(df)
#                 # testauc, testacc = evaluate(model, test_loader, model_name, save_test_path, interval_test=interval_test,question_to_question)
#                 print(f"testauc: {testauc}, testacc: {testacc}")
#                 save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
#                 # window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, save_test_window_path, interval_test=interval_test,question_to_question)
#         else:
#             if params["interval_test"] ==0:
#                 print(len(test_loader.dataset),len(test_window_loader.dataset))
#                 testauc, testacc = evaluate(model, test_loader, model_name, save_test_path)
#                 print(f"testauc: {testauc}, testacc: {testacc}")
#                 # print("------AAA---")
#                 # return # 函数立即返回，用于计算熵值
#                 save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
#                 window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, save_test_window_path)
                
#             else:
#                 # 从data_config中读取测试数据文件路径
#                 test_file_path = os.path.join(data_config["dpath"], data_config["test_original_file"])
#                 # 读取测试文件
#                 df = pd.read_csv(test_file_path)
#                 # 统计测试文件中，不同区间的学生uid，存储为dict("区间值":uid)
#                 interval_test = count_interval(df)
#                 testauc, testacc = evaluate(model, test_loader, model_name, save_test_path, interval_test=interval_test)
#                 print(f"testauc: {testauc}, testacc: {testacc}")
#                 save_test_window_path = os.path.join(save_dir, model.emb_type+"_test_window_predictions.txt")
#                 # window_testauc, window_testacc = evaluate(model, test_window_loader, model_name, save_test_window_path, interval_test=interval_test)
#         print(f"testauc: {testauc}, testacc: {testacc}, window_testauc: {window_testauc}, window_testacc: {window_testacc}")
 
#         question_testauc, question_testacc = -1, -1
#         question_window_testauc, question_window_testacc = -1, -1
  
#         dres = {
#             "testauc": testauc, "testacc": testacc, "window_testauc": window_testauc, "window_testacc": window_testacc,
#         }  

#         # print('AAAA')
        
#         q_testaucs, q_testaccs = -1,-1
#         qw_testaucs, qw_testaccs = -1,-1
#         if params["interval_test"] ==0:
#             if "test_question_file" in data_config and not test_question_loader is None:
#                 save_test_question_path = os.path.join(save_dir, model.emb_type+"_test_question_predictions.txt")
#                 if model.model_name in ["rekt","rekt500"]:
#                     q_testaucs, q_testaccs = evaluate_question(model, test_question_loader, model_name, fusion_type, save_test_question_path,question_to_question=question_to_question)
#                 else:
#                     print(f"save_test_question_path:{save_test_question_path}")
#                     q_testaucs, q_testaccs = evaluate_question(model, test_question_loader, model_name, fusion_type, save_test_question_path)
#                 for key in q_testaucs:
#                     dres["oriauc"+key] = q_testaucs[key]
#                 for key in q_testaccs:
#                     dres["oriacc"+key] = q_testaccs[key]
                
#             if "test_question_window_file" in data_config and not test_question_window_loader is None:
#                 save_test_question_window_path = os.path.join(save_dir, model.emb_type+"_test_question_window_predictions.txt")
#                 if model.model_name in ["rekt","rekt500"]:
#                     qw_testaucs, qw_testaccs = evaluate_question(model, test_question_window_loader, model_name, fusion_type, save_test_question_window_path,question_to_question=question_to_question)
#                 else:
#                     print("进了evaluate_question")
#                     qw_testaucs, qw_testaccs = evaluate_question(model, test_question_window_loader, model_name, fusion_type, save_test_question_window_path)
#                 for key in qw_testaucs:
#                     dres["windowauc"+key] = qw_testaucs[key]
#                 for key in qw_testaccs:
#                     dres["windowacc"+key] = qw_testaccs[key]
#         else:
#             if "test_question_file" in data_config and not test_question_loader is None:
#                 save_test_question_path = os.path.join(save_dir, model.emb_type+"_test_question_predictions.txt")
#                 if model.model_name in ["rekt","rekt500"]:
#                     q_testaucs, q_testaccs = evaluate_question(model, test_question_loader, model_name, fusion_type, save_test_question_path,interval_test=interval_test,question_to_question=question_to_question)
#                 else:
#                     q_testaucs, q_testaccs = evaluate_question(model, test_question_loader, model_name, fusion_type, save_test_question_path,interval_test=interval_test)
#                 for key in q_testaucs:
#                     dres["oriauc"+key] = q_testaucs[key]
#                 for key in q_testaccs:
#                     dres["oriacc"+key] = q_testaccs[key]
                
#             if "test_question_window_file" in data_config and not test_question_window_loader is None:
#                 save_test_question_window_path = os.path.join(save_dir, model.emb_type+"_test_question_window_predictions.txt")
#                 if model.model_name in ["rekt","rekt500"]:
#                     qw_testaucs, qw_testaccs = evaluate_question(model, test_question_window_loader, model_name, fusion_type, save_test_question_window_path,interval_test=interval_test,question_to_question=question_to_question)
#                 else:
#                     qw_testaucs, qw_testaccs = evaluate_question(model, test_question_window_loader, model_name, fusion_type, save_test_question_window_path,interval_test=interval_test)
#                 for key in qw_testaucs:
#                     dres["windowauc"+key] = qw_testaucs[key]
#                 for key in qw_testaccs:
#                     dres["windowacc"+key] = qw_testaccs[key] 

            
#         # print(f"testauc: {testauc}, testacc: {testacc}, window_testauc: {window_testauc}, window_testacc: {window_testacc}")
#         print(f"question_testauc: {question_testauc}, question_testacc: {question_testacc}, question_window_testauc: {question_window_testauc}, question_window_testacc: {question_window_testacc}")
        
#         print(dres)
#         if "windowauclate_mean" in dres.keys():
#             dres_interval_auc.append(dres["windowauclate_mean"])  # 只记录windowauclate_mean
#             dres_interval_acc.append(dres["windowacclate_mean"])  # 只记录windowacclate_mean
#         else:
#             dres_interval_auc.append(window_testauc)  # window_testauc
#             dres_interval_acc.append(window_testacc)  # window_testacc
#         raw_config = json.load(open(os.path.join(save_dir,"config.json")))
#         dres.update(raw_config['params'])

#         if params['use_wandb'] ==1:
#             wandb.log(dres)

#     if params["interval_test"] == 1:
#         # 对每一折测试指标求平均值
#         # 计算每个区间的平均值
#         averages_window_testauc = calculate_average(dres_interval_auc)
#         averages_window_testacc = calculate_average(dres_interval_acc)

#         # 打印每个区间的平均值
#         for interval, avg_value in averages_window_testauc.items():
#             print(f"windowauclate_mean: {interval}: {avg_value:.4f}")
#         for interval, avg_value in averages_window_testacc.items():
#             print(f"windowacclate_mean: {interval}: {avg_value:.4f}")
#     else:
#         # 计算取均值
#         final_auc_mean = np.mean(dres_interval_auc)
#         final_auc_var = np.std(dres_interval_auc)
#         final_acc_mean = np.mean(dres_interval_acc)
#         final_acc_var = np.std(dres_interval_acc)

#     print(f"average auc: {final_auc_mean:.4f}±{final_auc_var:.4f}")
#     print(f"average acc: {final_acc_mean:.4f}±{final_acc_var:.4f}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--bz", type=int, default=32)
#     parser.add_argument("--save_dir", type=str, default="saved_model")
#     parser.add_argument("--fusion_type", type=str, default="early_fusion,late_fusion")
#     parser.add_argument("--use_wandb", type=int, default=0)
#     parser.add_argument("--interval_test", type=int, default=0)

#     args = parser.parse_args()
#     print(args)
#     params = vars(args)
#     main(params)
