load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

cc_library(
    name = "sampler",
    srcs = ["sampler.cc"],
    hdrs = ["sampler.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//core:tensor",
    ],
)

cc_library(
    name = "engine",
    srcs = ["engine.cc"],
    hdrs = ["engine.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":sampler",
        "//core:tensor",
        "//model:config",
        "//model:transformer",
        "//model:weights",
        "//tokenizer:tokenizer",
    ],
)

cc_binary(
    name = "main",
    srcs = ["main.cc"],
    deps = [
        ":engine",
    ],
)
