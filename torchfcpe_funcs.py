"""مولّد تلقائياً — مكتبة torchfcpe لـ APL.

مكتبة torchfcpe للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية torchfcpe، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

TORCHFCPE_FUNCS = {
    "تورتشفكب_تورتش_ينتيرب_باتش_ينتيرب_ويث_ريبلاسيمينت_ديتاتش": "torchfcpe.torch_interp.batch_interp_with_replacement_detach",
    "تورتشفكب_تورتش_ينتيرب_تورتش_ينتيرب": "torchfcpe.torch_interp.torch_interp",
    "تورتشفكب_تورتش_ينتيرب_ونيت_نص": "torchfcpe.torch_interp.unit_text",
    "تورتشفكب_تولس_جلب_إعداد_جسون_ين_سام_مسار": "torchfcpe.tools.get_config_json_in_same_path",
    "تورتشفكب_تولس_جلب_ديفيك": "torchfcpe.tools.get_device",
    "تورتشفكب_تولس_دوت_قاموس": "torchfcpe.tools.DotDict",
    "تورتشفكب_تولس_سباون_واف_2_ميل": "torchfcpe.tools.spawn_wav2mel",
    "تورتشفكب_تولس_كاتش_لاشيء_ارجس_موست": "torchfcpe.tools.catch_none_args_must",
    "تورتشفكب_تولس_كاتش_لاشيء_ارجس_وبتي": "torchfcpe.tools.catch_none_args_opti",
    "تورتشفكب_موديل_كونفنيكست_كونف_ني_كست": "torchfcpe.model_convnext.ConvNeXt",
    "تورتشفكب_موديل_كونفنيكست_كونف_ني_كست_بلوك": "torchfcpe.model_convnext.ConvNeXtBlock",
    "تورتشفكب_موديل_كونفنيكست_كونف_ني_كست_بلوك_فوروارد": "torchfcpe.model_convnext.ConvNeXtBlock.forward",
    "تورتشفكب_موديل_كونفنيكست_كونف_ني_كست_فوروارد": "torchfcpe.model_convnext.ConvNeXt.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_CFN_ينكودير_لير": "torchfcpe.model_conformer_naive.CFNEncoderLayer",
    "تورتشفكب_موديل_كونفورمير_نيف_CFN_ينكودير_لير_فوروارد": "torchfcpe.model_conformer_naive.CFNEncoderLayer.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_افتراضي": "torchfcpe.model_conformer_naive.default",
    "تورتشفكب_موديل_كونفورمير_نيف_بدّل": "torchfcpe.model_conformer_naive.Transpose",
    "تورتشفكب_موديل_كونفورمير_نيف_بدّل_فوروارد": "torchfcpe.model_conformer_naive.Transpose.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_جاوسيان_ورثوجونال_عشوائي_ماتريكس": "torchfcpe.model_conformer_naive.gaussian_orthogonal_random_matrix",
    "تورتشفكب_موديل_كونفورمير_نيف_ديبث_ويس_كونف_1_د": "torchfcpe.model_conformer_naive.DepthWiseConv1d",
    "تورتشفكب_موديل_كونفورمير_نيف_ديبث_ويس_كونف_1_د_فوروارد": "torchfcpe.model_conformer_naive.DepthWiseConv1d.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_سوفتماكس_كيرنيل": "torchfcpe.model_conformer_naive.softmax_kernel",
    "تورتشفكب_موديل_كونفورمير_نيف_سيلف_اتينتيون": "torchfcpe.model_conformer_naive.SelfAttention",
    "تورتشفكب_موديل_كونفورمير_نيف_سيلف_اتينتيون_ريدراو_بروجيكتيون_ماتريكس": "torchfcpe.model_conformer_naive.SelfAttention.redraw_projection_matrix",
    "تورتشفكب_موديل_كونفورمير_نيف_سيلف_اتينتيون_فوروارد": "torchfcpe.model_conformer_naive.SelfAttention.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_فاست_اتينتيون": "torchfcpe.model_conformer_naive.FastAttention",
    "تورتشفكب_موديل_كونفورمير_نيف_فاست_اتينتيون_ريدراو_بروجيكتيون_ماتريكس": "torchfcpe.model_conformer_naive.FastAttention.redraw_projection_matrix",
    "تورتشفكب_موديل_كونفورمير_نيف_فاست_اتينتيون_فوروارد": "torchfcpe.model_conformer_naive.FastAttention.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_كالك_سام_بادينج": "torchfcpe.model_conformer_naive.calc_same_padding",
    "تورتشفكب_موديل_كونفورمير_نيف_كونفورمير_كونف_مودول": "torchfcpe.model_conformer_naive.ConformerConvModule",
    "تورتشفكب_موديل_كونفورمير_نيف_كونفورمير_كونف_مودول_فوروارد": "torchfcpe.model_conformer_naive.ConformerConvModule.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_كونفورمير_نيف_ينكودير": "torchfcpe.model_conformer_naive.ConformerNaiveEncoder",
    "تورتشفكب_موديل_كونفورمير_نيف_كونفورمير_نيف_ينكودير_فوروارد": "torchfcpe.model_conformer_naive.ConformerNaiveEncoder.forward",
    "تورتشفكب_موديل_كونفورمير_نيف_لينير_اتينتيون": "torchfcpe.model_conformer_naive.linear_attention",
    "تورتشفكب_موديل_كونفورمير_نيف_ورثوجونال_ماتريكس_مقطع": "torchfcpe.model_conformer_naive.orthogonal_matrix_chunk",
    "تورتشفكب_موديل_كونفورمير_نيف_يكسيستس": "torchfcpe.model_conformer_naive.exists",
    "تورتشفكب_موديل_كونفورمير_نيف_يمبتي": "torchfcpe.model_conformer_naive.empty",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE": "torchfcpe.models.CFNaiveMelPE",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_ترين_اند_لوس": "torchfcpe.models.CFNaiveMelPE.train_and_loss",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_جاوسيان_بلوريد_سينت_2_لاتينت": "torchfcpe.models.CFNaiveMelPE.gaussian_blurred_cent2latent",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_سينت_إلى_ف_0": "torchfcpe.models.CFNaiveMelPE.cent_to_f0",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_ف_0_إلى_سينت": "torchfcpe.models.CFNaiveMelPE.f0_to_cent",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_فوروارد": "torchfcpe.models.CFNaiveMelPE.forward",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_لاتينت_2_سينتس_ديكودير": "torchfcpe.models.CFNaiveMelPE.latent2cents_decoder",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_لاتينت_2_سينتس_لوكال_ديكودير": "torchfcpe.models.CFNaiveMelPE.latent2cents_local_decoder",
    "تورتشفكب_موديلس_CF_نيف_ميل_PE_ينفير": "torchfcpe.models.CFNaiveMelPE.infer",
    "تورتشفكب_موديلس_ينفير_بوندليد_ينفير_موديل_ونيت_تيست": "torchfcpe.models_infer.bundled_infer_model_unit_test",
    "تورتشفكب_موديلس_ينفير_سباون_بوندليد_ينفير_موديل": "torchfcpe.models_infer.spawn_bundled_infer_model",
    "تورتشفكب_موديلس_ينفير_سباون_موديل": "torchfcpe.models_infer.spawn_model",
    "تورتشفكب_موديلس_ينفير_سباون_ينفير_موديل_فروم_بت": "torchfcpe.models_infer.spawn_infer_model_from_pt",
    "تورتشفكب_موديلس_ينفير_سباون_ينفير_موديل_فروم_ونكس": "torchfcpe.models_infer.spawn_infer_model_from_onnx",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE": "torchfcpe.models_infer.InferCFNaiveMelPE",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_جلب_ديفيك": "torchfcpe.models_infer.InferCFNaiveMelPE.get_device",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_جلب_موديل_سر": "torchfcpe.models_infer.InferCFNaiveMelPE.get_model_sr",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_جلب_موديل_ف_0_مدى": "torchfcpe.models_infer.InferCFNaiveMelPE.get_model_f0_range",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_جلب_ميل_إعداد": "torchfcpe.models_infer.InferCFNaiveMelPE.get_mel_config",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_جلب_هوب_حجم": "torchfcpe.models_infer.InferCFNaiveMelPE.get_hop_size",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_جلب_هوب_حجم_مس": "torchfcpe.models_infer.InferCFNaiveMelPE.get_hop_size_ms",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_فوروارد": "torchfcpe.models_infer.InferCFNaiveMelPE.forward",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_PE_ينفير": "torchfcpe.models_infer.InferCFNaiveMelPE.infer",
    "تورتشفكب_موديلس_ينفير_ينفير_CF_نيف_ميل_بيونكس": "torchfcpe.models_infer.InferCFNaiveMelPEONNX",
    "تورتشفكب_ميل_فن_ليبروسا_تيني": "torchfcpe.mel_fn_librosa.tiny",
    "تورتشفكب_ميل_فن_ليبروسا_فت_فريكوينسيس": "torchfcpe.mel_fn_librosa.fft_frequencies",
    "تورتشفكب_ميل_فن_ليبروسا_ميل": "torchfcpe.mel_fn_librosa.mel",
    "تورتشفكب_ميل_فن_ليبروسا_ميل_إلى_هز": "torchfcpe.mel_fn_librosa.mel_to_hz",
    "تورتشفكب_ميل_فن_ليبروسا_ميل_فريكوينسيس": "torchfcpe.mel_fn_librosa.mel_frequencies",
    "تورتشفكب_ميل_فن_ليبروسا_نورماليز": "torchfcpe.mel_fn_librosa.normalize",
    "تورتشفكب_ميل_فن_ليبروسا_هز_إلى_ميل": "torchfcpe.mel_fn_librosa.hz_to_mel",
    "تورتشفكب_ميل_يكستراكتور_ديناميك_مدى_كومبريسيون_تورتش": "torchfcpe.mel_extractor.dynamic_range_compression_torch",
    "تورتشفكب_ميل_يكستراكتور_ميل_مودول": "torchfcpe.mel_extractor.MelModule",
    "تورتشفكب_ميل_يكستراكتور_ميل_يكستراكتور": "torchfcpe.mel_extractor.MelExtractor",
    "تورتشفكب_ميل_يكستراكتور_هان_نافذة": "torchfcpe.mel_extractor.HannWindow",
    "تورتشفكب_ميل_يكستراكتور_هان_نافذة_فوروارد": "torchfcpe.mel_extractor.HannWindow.forward",
    "تورتشفكب_ميل_يكستراكتور_واف_2_ميل": "torchfcpe.mel_extractor.Wav2Mel",
    "تورتشفكب_ميل_يكستراكتور_واف_2_ميل_ديفيك": "torchfcpe.mel_extractor.Wav2Mel.device",
    "تورتشفكب_ميل_يكستراكتور_واف_2_ميل_مودول": "torchfcpe.mel_extractor.Wav2MelModule",
    "تورتشفكب_ميل_يكستراكتور_واف_2_ميل_مودول_ديفيك": "torchfcpe.mel_extractor.Wav2MelModule.device",
    "تورتشفكب_ميل_يكستراكتور_ونيت_نص": "torchfcpe.mel_extractor.unit_text",
}

TORCHFCPE_CONSTS = {
}

IMPORT_MODULES = ['torchfcpe', 'torchfcpe.mel_extractor', 'torchfcpe.mel_fn_librosa', 'torchfcpe.model_conformer_naive', 'torchfcpe.model_convnext', 'torchfcpe.models', 'torchfcpe.models_infer', 'torchfcpe.tools', 'torchfcpe.torch_interp']
IMPORT_CHECK = r"(?<![\w.])(?:torchfcpe)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

TORCHFCPE_HELP = [
    "# torchfcpe - مكتبة torchfcpe للغة APL",
]

_TORCHFCPE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _torchfcpe_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in TORCHFCPE_CONSTS:
        return TORCHFCPE_CONSTS[word]
    if word in TORCHFCPE_FUNCS:
        return TORCHFCPE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def TORCHFCPE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _TORCHFCPE_TOKEN.sub(_torchfcpe_replace, text)
