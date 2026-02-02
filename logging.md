
01.10
1. jax因显卡驱动不够12.9，产生报错
    1.1 Meta_learning_cable_references.py 谱归一化关闭
    1.2 ddp_vmap_jax 开头jax.config.update("jax_platform_name", "cpu")