from rldx.data.embodiment_tags import EmbodimentTag


dataset_mix = {
    "calvin": [
        {
            "dataset_name": "calvin_task_ABC_D_lerobot_0_4",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "calvin_task_ABC_D_lerobot_1_4",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "calvin_task_ABC_D_lerobot_2_4",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "calvin_task_ABC_D_lerobot_3_4",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
    ],
    "rldx1_midtrain_allex": [
        {
            "dataset_name": "real_allex",
            "mix_ratio": 0.5,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "robocurate_contiguous_seen_img_seen_instruction",
            "mix_ratio": 0.15,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "robocurate_i2i_img_novel_instruction",
            "mix_ratio": 0.25,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "robocurate_seen_img_novel_instruction",
            "mix_ratio": 0.1,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
    ],
    "rldx1_midtrain_droid": [
        {
            "dataset_name": "droid_public",
            "mix_ratio": 0.8,
            "embodiment_tag": EmbodimentTag.OXE_DROID,
        },
        {
            "dataset_name": "droid_inhouse_collected",
            "mix_ratio": 0.2,
            "embodiment_tag": EmbodimentTag.OXE_DROID,
        },
    ],
    # FineAct g0_pretrain_v1 (OXE 29개 + simulation_gr1 0.4 가중치를
    # gr1_unified.* 24개로 균등 분할). Root: /NHNHOME/data/wook/dataset/g0_pretrained
    # gr1_unified.* 는 RLDX 컨벤션 따라 GENERAL_EMBODIMENT 로 매핑 (gr1_config.py 가
    # 등록). 학습에 쓰려면 OXE_* / HUMANOID_* / ACTION_NET / GENERAL_EMBODIMENT
    # 에 대응되는 modality_config 파일을 --modality-config-path 로 넘겨야 하며,
    # pt_data_config.py 가 gr1_config.py 를 chain-import 하므로 그 하나만 넘기면 됨.
    "g0_pretrain_v1": [
        {"dataset_name": "fractal20220817_data", "mix_ratio": 0.08, "embodiment_tag": EmbodimentTag.OXE_FRACTAL},
        {"dataset_name": "kuka", "mix_ratio": 0.08, "embodiment_tag": EmbodimentTag.OXE_KUKA},
        {"dataset_name": "bridge_orig", "mix_ratio": 0.08, "embodiment_tag": EmbodimentTag.OXE_BRIDGE_ORIG},
        {"dataset_name": "taco_play", "mix_ratio": 0.0168, "embodiment_tag": EmbodimentTag.OXE_TACO},
        {"dataset_name": "jaco_play", "mix_ratio": 0.003, "embodiment_tag": EmbodimentTag.OXE_JACO},
        {"dataset_name": "berkeley_cable_routing", "mix_ratio": 0.0016, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_CABLE_ROUTING},
        {"dataset_name": "roboturk", "mix_ratio": 0.013, "embodiment_tag": EmbodimentTag.OXE_ROBOTURK},
        {"dataset_name": "viola", "mix_ratio": 0.006, "embodiment_tag": EmbodimentTag.OXE_VIOLA},
        {"dataset_name": "berkeley_autolab_ur5", "mix_ratio": 0.006, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_AUTOLAB_UR5},
        {"dataset_name": "toto", "mix_ratio": 0.01, "embodiment_tag": EmbodimentTag.OXE_TOTO},
        {"dataset_name": "language_table", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.OXE_LANGUAGE_TABLE},
        {"dataset_name": "stanford_hydra_dataset_converted_externally_to_rlds", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.OXE_STANFORD_HYDRA},
        {"dataset_name": "austin_buds_dataset_converted_externally_to_rlds", "mix_ratio": 0.0012, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_BUDS},
        {"dataset_name": "nyu_franka_play_dataset_converted_externally_to_rlds", "mix_ratio": 0.004, "embodiment_tag": EmbodimentTag.OXE_NYU_FRANKA_PLAY},
        {"dataset_name": "furniture_bench_dataset_converted_externally_to_rlds", "mix_ratio": 0.014, "embodiment_tag": EmbodimentTag.OXE_FURNITURE_BENCH},
        {"dataset_name": "ucsd_kitchen_dataset_converted_externally_to_rlds", "mix_ratio": 0.0002, "embodiment_tag": EmbodimentTag.OXE_UCSD_KITCHEN},
        {"dataset_name": "austin_sailor_dataset_converted_externally_to_rlds", "mix_ratio": 0.012, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_SAILOR},
        {"dataset_name": "austin_sirius_dataset_converted_externally_to_rlds", "mix_ratio": 0.01, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_SIRIUS},
        {"dataset_name": "dlr_edan_shared_control_converted_externally_to_rlds", "mix_ratio": 0.0004, "embodiment_tag": EmbodimentTag.OXE_DLR_EDAN_SHARED_CONTROL},
        {"dataset_name": "iamlab_cmu_pickup_insert_converted_externally_to_rlds", "mix_ratio": 0.005, "embodiment_tag": EmbodimentTag.OXE_IAMLAB_CMU_PICKUP_INSERT},
        {"dataset_name": "utaustin_mutex", "mix_ratio": 0.012, "embodiment_tag": EmbodimentTag.OXE_UTAUSTIN_MUTEX},
        {"dataset_name": "berkeley_fanuc_manipulation", "mix_ratio": 0.004, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_FANUC_MANIPULATION},
        {"dataset_name": "cmu_stretch", "mix_ratio": 0.0008, "embodiment_tag": EmbodimentTag.OXE_CMU_STRETCH},
        {"dataset_name": "bc_z", "mix_ratio": 0.04, "embodiment_tag": EmbodimentTag.OXE_BC_Z},
        {"dataset_name": "fmb_dataset", "mix_ratio": 0.04, "embodiment_tag": EmbodimentTag.OXE_FMB_DATASET},
        {"dataset_name": "dobbe", "mix_ratio": 0.01, "embodiment_tag": EmbodimentTag.OXE_DOBBE},
        # FineAct 의 OXE_HUMANOID_EVERYDAY_* / OXE_ACTION_NET 은 RLDX 에선
        # OXE_ 접두사 없이 정의돼 있어서 그대로 매핑.
        {"dataset_name": "humanoid_everyday_g1", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.HUMANOID_EVERYDAY_G1},
        {"dataset_name": "humanoid_everyday_h1", "mix_ratio": 0.025, "embodiment_tag": EmbodimentTag.HUMANOID_EVERYDAY_H1},
        {"dataset_name": "action_net", "mix_ratio": 0.05, "embodiment_tag": EmbodimentTag.ACTION_NET},
        # simulation_gr1 expansion: FineAct 에선 build 시 simulation_gr1
        # (mix_ratio=0.4) 가 gr1_unified.* 24 개로 fan-out 되며 가중치가 균등
        # 분할됨. RLDX 는 fan-out 로직이 없어 명시적으로 풀어둠.
        # 합계 = 0.4 / 24 * 24 = 0.4 로 유지.
        {"dataset_name": "gr00t_unified/gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
        {"dataset_name": "gr00t_unified/gr1_unified.PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000", "mix_ratio": 0.4 / 24, "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT},
    ],
    "gr1_tabletop_1000demo": [
        {
            "dataset_name": "gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PnPPotatoToMicrowaveClose_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PnPWineToCabinetClose_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromCuttingboardToBasketSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromCuttingboardToPanSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromCuttingboardToPotSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlacematToBasketSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlacematToBowlSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlacematToPlateSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlacematToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlateToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlateToPanSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromPlateToPlateSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromTrayToCardboardboxSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromTrayToPotSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromTrayToTieredbasketSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
        {
            "dataset_name": "gr1_unified.PosttrainPnPNovelFromTrayToTieredshelfSplitA_GR1ArmsAndWaistFourierHands_1000",
            "mix_ratio": 1.0,
            "embodiment_tag": EmbodimentTag.GENERAL_EMBODIMENT,
        },
    ],
    # FineAct 의 OXE Magic Soup 23-dataset 조합 (gr00t/data/rlds/oxe/mixtures.py
    # 의 "oxe_magic_soup" 키). 주석 처리된 bridge_oxe / nyu_door_opening / bc_z /
    # uiuc_d3field 4개는 동일하게 제외. 가중치는 mixtures.py 원본 값을 그대로
    # 사용하며, sharded_mixture_dataset 가 합 1.0 으로 재정규화함.
    # Root: /NHNHOME/data/wook/dataset/g0_pretrained
    "oxe_magic_soup": [
        {"dataset_name": "fractal20220817_data", "mix_ratio": 0.54087122203, "embodiment_tag": EmbodimentTag.OXE_FRACTAL},
        {"dataset_name": "kuka", "mix_ratio": 0.8341046294, "embodiment_tag": EmbodimentTag.OXE_KUKA},
        {"dataset_name": "bridge_orig", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_BRIDGE_ORIG},
        {"dataset_name": "taco_play", "mix_ratio": 2.0, "embodiment_tag": EmbodimentTag.OXE_TACO},
        {"dataset_name": "jaco_play", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_JACO},
        {"dataset_name": "berkeley_cable_routing", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_CABLE_ROUTING},
        {"dataset_name": "roboturk", "mix_ratio": 2.0, "embodiment_tag": EmbodimentTag.OXE_ROBOTURK},
        {"dataset_name": "viola", "mix_ratio": 2.0, "embodiment_tag": EmbodimentTag.OXE_VIOLA},
        {"dataset_name": "berkeley_autolab_ur5", "mix_ratio": 2.0, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_AUTOLAB_UR5},
        {"dataset_name": "toto", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_TOTO},
        {"dataset_name": "language_table", "mix_ratio": 0.1, "embodiment_tag": EmbodimentTag.OXE_LANGUAGE_TABLE},
        {"dataset_name": "stanford_hydra_dataset_converted_externally_to_rlds", "mix_ratio": 2.0, "embodiment_tag": EmbodimentTag.OXE_STANFORD_HYDRA},
        {"dataset_name": "austin_buds_dataset_converted_externally_to_rlds", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_BUDS},
        {"dataset_name": "nyu_franka_play_dataset_converted_externally_to_rlds", "mix_ratio": 3.0, "embodiment_tag": EmbodimentTag.OXE_NYU_FRANKA_PLAY},
        {"dataset_name": "furniture_bench_dataset_converted_externally_to_rlds", "mix_ratio": 0.1, "embodiment_tag": EmbodimentTag.OXE_FURNITURE_BENCH},
        {"dataset_name": "ucsd_kitchen_dataset_converted_externally_to_rlds", "mix_ratio": 2.0, "embodiment_tag": EmbodimentTag.OXE_UCSD_KITCHEN},
        {"dataset_name": "austin_sailor_dataset_converted_externally_to_rlds", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_SAILOR},
        {"dataset_name": "austin_sirius_dataset_converted_externally_to_rlds", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_AUSTIN_SIRIUS},
        {"dataset_name": "dlr_edan_shared_control_converted_externally_to_rlds", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_DLR_EDAN_SHARED_CONTROL},
        {"dataset_name": "iamlab_cmu_pickup_insert_converted_externally_to_rlds", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_IAMLAB_CMU_PICKUP_INSERT},
        {"dataset_name": "utaustin_mutex", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_UTAUSTIN_MUTEX},
        {"dataset_name": "berkeley_fanuc_manipulation", "mix_ratio": 2.0, "embodiment_tag": EmbodimentTag.OXE_BERKELEY_FANUC_MANIPULATION},
        {"dataset_name": "cmu_stretch", "mix_ratio": 1.0, "embodiment_tag": EmbodimentTag.OXE_CMU_STRETCH},
    ],
}
