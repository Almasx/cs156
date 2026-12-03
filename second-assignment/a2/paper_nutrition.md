# A Free Calorie Estimator for My Meal Photos

Almas Sapar

## Introduction

One evening in November I photographed my dinner of steak, salad and roasted sweet potato cubes at home.

For two years I photographed most of my meals on my phone, at home, in restaurants and at a canteen with oak trays. I never weighed my food, so the archive has no ground truth for what I ate. Recent vision language models can look at a photo of a plate and return an estimate of its mass, calories and macronutrients. A 2026 benchmark on Nutrition5k found that Gemini 3 Flash was the most accurate of ten models on calories, with a mean absolute error of 80.7 kcal and a concordance of 0.767 against weighed values, where a concordance of 1 means identical numbers (Sterling et al., 2026). That benchmark used overhead photos of single cafeteria plates (Thames et al., 2021), while my photos are angled, often shared and full of context such as tables, trays and other dishes. For my training an estimate does not have to be exact, as long as it is consistent and roughly right, because I judge my eating against the trend of my body weight, and a steady bias does not hide that trend unless I am cutting aggressively.

I track what I eat, and I want a free local model that gives a calorie estimate from a meal photo. Gemini can label photos but a call costs money and needs the network, so I use Gemini as the teacher and test whether a small local student can learn its label. The teacher label is only worth copying if it is stable and comes from the food, so I first check how consistent Gemini is and how much of the estimate comes from the food and how much from the scene. All my labels come from Gemini, so I measure how well the Gemini label can be reproduced and where it comes from, and not how many calories were on the plate. I use Gemini 3 Flash and Gemini 3.1 Flash Lite as labelers, repeat every call to see how stable the labels are, and compare the two models.

I train a small model that learns to copy the Gemini label from frozen image encoders, CLIP, DINOv2 and ResNet50, which are pretrained networks that turn a photo into a vector of numbers. I call this model the student because Gemini is the teacher, and I use occlusion maps to check which parts of a photo the student relies on. As a check on the teacher, I cut the food out of each photo with GroundingDINO, which finds objects from a text prompt, and SAM, which outlines them, and create four versions of each photo. These are the full photo, the food alone, the food alone warped to look overhead like Nutrition5k, and the scene with the food painted out. Sending all four to Gemini turns segmentation into a check on what the teacher uses.

A free local model cuts the error of a mean guess from 336 to 255 kcal. With the food painted out, Gemini still reaches a concordance of 0.462 with its own full photo label, so the scene carries a real part of the teacher label. Warping the cutout to an overhead view did not help.

## Pipeline

![pipeline](nut/figs/pipeline.png)

Figure 1. The pipeline. The four versions of each photo go both to Gemini and to the frozen encoders, and the Gemini label of the full photo is the target of the student models.

In Figure 1 the photos are resized and labeled by Gemini. The food is then cut out of each photo, and the four versions of each photo go both to Gemini again and to frozen image encoders. The student models then learn to reproduce the Gemini label of the full photo from the embeddings.

The code and the executed notebook are at https://github.com/Almasx/cs156/tree/main/second-assignment. The scripts in `nut/` produce the images, masks and embeddings, and the notebook reads their outputs and runs every analysis.

## What Is New and What Is Reused

This assignment uses a new data set, my meal photos, instead of the gym logs of the first pipeline. Three ideas carry over from the first pipeline. The first is the comparison against a mean guess baseline. The second is the run to run gap, which in the first pipeline was the change between two consecutive sets and here is the change between two Gemini runs on the same photo. The third is grouped cross validation with a group bootstrap, which here groups photos of the same plate. Ridge regression was also unpacked in the first pipeline.

The burst groups in `meta.csv` and the hand labels for setting, container and oak tray in `labels_v2.csv` were made before this assignment from the same photos, and I use them only as grouping and as baselines. Everything else is new. On the modeling side the new steps are an RBF kernel ridge regression, PCA before ridge, and features from a convolutional network (ResNet50) next to two vision transformers. The rest of the pipeline is also new, namely the Gemini labeling, the segmentation and the four conditions, the plate rectification, the measure of how much of the label a condition keeps and the occlusion analysis.

The main labeler is Gemini 3 Flash, and Gemini 3.1 Flash Lite serves as a second opinion for comparison. The main student is ridge regression on DINOv2 embeddings, and the CLIP and ResNet50 encoders, kernel ridge and PCA with ridge are alternatives that show whether that choice matters. The mean guess, the hand labels, the food area and the shuffled labels are baselines.

## Data

I hand-selected 145 meal photos from my Photos app and removed 4 that were blurry or half eaten, which left 141. I called a photo blurry when the variance of its Laplacian, a measure of how much fine edge detail it has, was below 40, and half eaten when both runs of Gemini 3 Flash reported that at most 80% of the food remained. One photo was blurry and three were half eaten. Before any photo leaves my machine, `prep.py` rotates it, resizes the long side to 1024 pixels and saves it again as JPEG, which drops all EXIF fields including the GPS coordinates.

Photos in a burst show the same plate seconds apart, so a model could memorize one and be scored on its twin. I grouped photos by the burst groups from the file times and merged any two photos whose CLIP embeddings have a cosine similarity above 0.95. This gives 125 groups for the 141 photos and 118 groups for the 134 photos of the condition analysis, and every split and bootstrap below resamples whole groups. Photos in the same group are not independent, so resampling groups instead of single photos keeps the confidence intervals honest.

## Data Labeling

My photos carry no weighed values, so every label in this project, the mass, calories and macronutrients of each meal, was produced by two Gemini models, Gemini 3 Flash and Gemini 3.1 Flash Lite, that look at a plate and write the numbers down. Gemini 3 Flash is the main labeler, because the benchmark of Sterling et al. (2026) found it the most accurate of ten models on calories, and Gemini 3.1 Flash Lite gives a second opinion on the same photos. Both are vision language models. They cut an image into patches, embed every patch as a vector, and feed these image tokens together with the text tokens into a transformer. Its core operation is scaled dot product attention,

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left({{\frac{QK^\top}{\sqrt{d}}}}\right){{V}},$$

where every token forms a query $q$, a key $k$ and a value $v$ by linear maps of its embedding and $d$ is the key dimension, so each output is a weighted mean of all values with weights given by how well its query matches each key, which lets the token that writes a calorie number weigh every image patch. Most of the pretrained models in this project rest on the same operation, namely the vision transformers in CLIP, DINOv2 and SAM and the cross attention between text and image in GroundingDINO. ResNet50 is convolutional and is described with the student. If two runs on the same photo agree closely, the label is stable enough to serve as a target. If they do not, no student model could be trusted to copy it.

I asked Gemini for a fixed JSON answer with the dish name, its components and the total mass, kcal, protein, carbohydrate and fat, and I kept the default temperature, which Google recommends for Gemini 3 models (Google, 2026), so two runs on the same photo show how stable a label is.

Each request sends the photo with a fixed system prompt and a response schema, so Gemini returns typed JSON rather than free text. Every answer is cached on disk under a hash of the model, the prompt version, the instruction name, the repeat number and the image bytes, so the notebook reruns without a new call, and a change in any of these starts a new request. Requests run in a thread pool and retry with exponential backoff when the API is rate limited or briefly unavailable, and a failed photo is kept as an error instead of stopping the run. The harness made 1782 requests, with 0 errors.

Published work puts the calorie concordance of Gemini 3 Flash at 0.767 on overhead Nutrition5k plates (Sterling et al., 2026), and Mu et al. (2025) found calorie errors of 40.6% to 42.3% for large models on phone photos like mine, so I treat the absolute accuracy of the labels on my photos as unknown and measure only how consistent they are.

I measure agreement with Lin's concordance correlation coefficient (Lin, 1989), the metric of the benchmark,

$$\rho_c = \frac{2\,{{\mathrm{cov}(x, y)}}}{{{\sigma_x^2 + \sigma_y^2 + (\mu_x - \mu_y)^2}}}.$$

Unlike Pearson correlation, the covariance term rises when the two sets of labels move up and down together, and the term $(\mu_x - \mu_y)^2$ penalizes a constant offset, so two labelers who rank meals the same way but disagree on scale still get a lower score. A value near 1 means that two sets of labels give the same number for the same meal. A low value between two runs of one model would mean that the labels are mostly noise.

![agreement](nut/figs/agreement.png)

Figure 2. Calorie labels of two runs of Gemini 3 Flash (left) and of Gemini 3 Flash against Gemini 3.1 Flash Lite (right), on log axes. The dashed line is perfect agreement.

The two runs of Gemini 3 Flash agree closely, with a calorie concordance of 0.961 (95% group bootstrap interval 0.936 to 0.979) and a median relative gap of about 10% between runs, as the left panel of Figure 2 shows. I resample whole meal groups with replacement 2000 times, recompute the metric each time and take the 2.5th and 97.5th percentiles. Resampling groups instead of photos keeps near-duplicate photos of one meal from making the interval look narrower than it is. The two models agree much less, with a concordance of 0.769 (0.628 to 0.883). Part of this gap is scale, since Gemini 3 Flash gives a mean of 793 kcal per photo and Gemini 3.1 Flash Lite 644 kcal. After I rescale the Lite labels to the same mean, the concordance rises only to 0.846, which suggests that scale accounts for about a third of the gap and that the models also rank meals differently.

Agreement is not accuracy, because two models can share the same bias. I therefore treat the run to run agreement as the best score that anything else can reach. No student model and no image condition can be expected to agree with a Gemini label better than Gemini agrees with itself.

## Image Conditions

A label that leans on the table, the trays or the restaurant setting is a shortcut, a feature that goes with calories in my photos but is not the food. A student trained on such a label would learn the shortcut and fail when I eat somewhere new. I cannot look inside Gemini, so the way to test what it uses is to remove one part of the input and see how much the label changes, which is an ablation.

I send four versions of each photo to Gemini, and each one answers a different question. The full photo is what Gemini normally sees, so it is the reference. The cutout keeps only the food mask on a flat grey background at the original position and size, and it asks whether the food alone is enough. The background version paints the food mask, grown by 12 pixels, in flat grey and keeps the table, the trays and the other dishes, and it asks how much they give away, so it comes with a different instruction that asks Gemini to guess the missing meal from the setting. The warped cutout undoes the camera tilt of the cutout, and it tests a domain shift between the overhead Nutrition5k photos and my angled ones, so if the camera angle explained the gap, making mine look overhead should bring the label closer. Figure 3 shows the four versions of one photo.

The cutout and the background version both need the food found in every photo, and two pretrained models do this. GroundingDINO (Liu et al., 2023) is an open vocabulary detector. It takes a text prompt such as "food. plate. bowl. tray. pan." and fuses text and image features with cross attention, instead of predicting a fixed list of classes, so a box is kept for a phrase when the features of the box match the features of the word. It works when the box surrounds the dish and fails when it surrounds the whole table.

Boxes are coarse, so I pass each box to SAM, the Segment Anything Model (Kirillov et al., 2023). SAM encodes the image once with a vision transformer into a feature map $F$, and its decoder turns a prompt box into an output vector $o$ that is compared with every pixel,

$$m(x, y) = \sigma\left({{o}}^\top {{F(x, y)}}\right),$$

so a pixel belongs to the mask when the sigmoid of the dot product is above one half. For an ambiguous box SAM returns three candidate masks with a predicted quality score. It works when the mask covers the food and nothing else, and it fails when the mask takes a plate rim or misses a side dish, and the manual check below counts these failures.

When SAM returned the white rim of the plate and not the food, I kept the most confident mask whose area is at least 0.6 of its convex hull, because a rim is a thin ring and a pile of food is compact. I then inspected every cutout and marked 7 photos where the mask still missed most of the food, so the condition analysis and the student models use the remaining 134 photos.

The warp rests on a simple fact. A round plate seen at an angle $\theta$ from overhead looks like an ellipse whose minor axis is shorter by a factor $\cos\theta$. I fit an ellipse to the container mask with OpenCV's least squares fit, which gives the center $c$, the semi axes $a \ge b$ and the direction $u$ of the minor axis. Stretching the image along $u$ by $a/b$ turns the ellipse back into a circle,

$$x' = c + \left(I + \left({{\tfrac{a}{b}}} - 1\right) {{u u^\top}}\right)(x - c), \qquad \hat\theta = \arccos\left(\tfrac{b}{a}\right).$$

This is an affine approximation of the true perspective homography. It is exact for a flat disk viewed from far away and wrong for the height of the food, which it stretches too. I only warp when the container really is an ellipse. Rectangular trays and glass dishes fail the ellipse test, so 77 of the 134 photos received a warp, with a median estimated tilt of 26 degrees. If the overhead view helps, the warped cutout should agree better with the full photo than the plain cutout does, and if it does not, the tilt is not what limits the estimate.

![conditions](nut/figs/conditions_example.png)

Figure 3. The four versions of one photo.

![conditions](nut/figs/conditions_ccc.png)

Figure 4. Concordance of each condition with the first full photo run. The grey bars use only the 77 photos with a usable plate ellipse.

To summarize how much of the full photo label a condition keeps, I define the share of the label kept

$$R_c = 1 - \frac{\frac1n\sum_i ({{\hat y_{c,i}}} - {{\hat y_{\mathrm{full},i}}})^2}{\mathrm{Var}({{\hat y_{\mathrm{full}}}})},$$

the $R^2$ of using the label of condition $c$ as a prediction of the full photo label. On my photos the numerator is the average squared gap between the label of a condition such as the cutout and the full photo label of the same meal, and the denominator is the variance of the full photo labels, which is how much my meals differ from one another. A value of 1 means the condition gives the same label, and 0 means it is no better than guessing the average meal. I use the first full photo run as the reference, so the second full photo run shows the best score that any condition could reach. Table 1 and Figure 4 report the results.

| Condition | What the image shows | Photos | CCC with full photo run 1 | Label kept $R_c$ | Median kcal ratio to full |
|---|---|---|---|---|---|
| Full photo, run 2 | The same photo sent again, which measures run to run noise | 134 | 0.964 | 0.931 | 1.01 |
| Cutout | Only the food pixels on flat grey | 134 | 0.777 | 0.666 | 0.89 |
| Cutout, run 2 | The cutout sent again | 134 | 0.738 | 0.616 | 0.84 |
| Background | The scene and the grey outline of the food, with a prompt to guess the missing meal | 134 | 0.462 | 0.273 | 1.02 |
| Cutout on round plates | The cutout, restricted to photos with a usable plate ellipse | 77 | 0.618 | 0.324 | 0.90 |
| Warped | The cutout stretched so the plate becomes a circle | 77 | 0.446 | 0.010 | 0.83 |

Table 1. Agreement of Gemini 3 Flash labels under each condition with its first run on the full photo.

The cutout keeps most of the label but not all. Its concordance of 0.777 is 0.187 below the second full run (0.126 to 0.294). Noise does not explain the gap, because its own two runs agree at 0.909. It is shifted, with a median of 0.89 times the full photo kcal, and Gemini lists a median of 5 components instead of 6. Part of this probably comes from the segmentation dropping sauces and small sides, and part from the model losing scale references such as the plate and the fork.

The background version shows how much the scene alone gives away. With the food painted out, Gemini still reaches a concordance of 0.462 and a share kept of 0.273. This version is more than the scene alone, because it keeps the grey outline of the food, which shows its size relative to the plate, and in some photos small pieces of food outside the mask, and its prompt asked Gemini to use the shape of the masked area. The scene together with the outline of the food therefore carries about a quarter of the variation in the labels. The cutout beats the background by 0.314 in concordance (0.053 to 0.509), so the food itself is the larger source. Gemini 3.1 Flash Lite shows the same order, with 0.756 for the cutout and 0.337 for the background against its own full photo label.

The warp did not help. On the 77 round plates the warped cutout reached a concordance of 0.446 against 0.618 for the plain cutout. The difference of 0.172 has an interval from −0.043 to 0.398, so the warp gave lower agreement, although the interval includes zero. It changed the estimated mass by a median of only −2%, and this change was unrelated to the tilt (Spearman rank correlation 0.00). If the overhead view were what makes Nutrition5k easy, a larger tilt should have produced a larger correction, and it did not. The two Gemini models also disagree more on steeply tilted photos, with a Spearman correlation of 0.29 on the 77 round plates, which is the problem the warp was meant to fix.

## Student Model

The student learns the Gemini 3 Flash label, the mean of its two runs, from a photo. It learns only this final calorie number from frozen embeddings, so it imitates the teacher's labels and is not a distillation of Gemini's internal outputs or probabilities. With 134 photos a network trained from scratch would overfit, so I use transfer learning. The encoders were pretrained on large general image collections, and I reuse their frozen features and fit only a small ridge head on top. The main student is ridge regression on DINOv2 embeddings, and the CLIP and ResNet50 encoders, PCA with ridge and kernel ridge regression are the alternatives. An embedding has hundreds of dimensions and I have 134 photos, so the questions are whether a straight line is enough and whether a few directions are enough, and kernel ridge and PCA with ridge answer them.

I chose three encoders that differ in what they were trained to do, so a gap between them shows what the label depends on. DINOv2 small (Oquab et al., 2023) is the main encoder, because judging a portion needs the layout and the parts of a dish, and it is trained without labels so that two crops of one photo give the same output. If DINOv2 features carry portion information, its student should beat the mean guess by more than the bootstrap interval, and if it only matches the shuffled label baseline, the features add nothing. CLIP ViT B/32 (Radford et al., 2021) is trained on 400 million image and caption pairs so that a photo and its caption land close together, so it may encode the name of a dish better than its size, and if it beat DINOv2 the label would depend more on what the dish is than on how much of it there is.

ResNet50 (He et al., 2016) is the third encoder and the only convolutional one. It slides small learned kernels over the image, $h = \sigma({{W}} * x + b)$, where $*$ is convolution and $\sigma$ the ReLU, so the same detector of an edge or a texture is reused at every position, and its features are organized around the ImageNet object categories. If ResNet50 did as well as the transformers, local texture and food category would be enough for this task. I loaded the pretrained models with Hugging Face Transformers, OpenCLIP and timm (see References).

On each embedding I fit regressions with scikit learn (Pedregosa et al., 2011) to $\log$ kcal, because calories are skewed and errors are roughly proportional. The code standardizes every embedding dimension first and fits an intercept, so the formulas below describe centered data. Ridge regression solves

$$\hat\beta = \arg\min_\beta {{\|y - X\beta\|^2}} + {{\alpha\|\beta\|^2}},$$

and setting the gradient with respect to $\beta$ to zero gives

$${{\hat\beta}} = (X^\top X + {{\alpha I}})^{-1}X^\top y,$$

where $X$ holds the standardized embeddings of the training photos, one row per photo, $y$ the log kcal labels and $\alpha$ the penalty. With more dimensions than photos the matrix $X^\top X$ cannot be inverted, and adding $\alpha I$ makes it invertible. The penalty also keeps the weights small, so with more features than photos the model cannot simply memorize the training photos.

Kernel ridge regression tests whether a straight line is enough. It predicts $\hat f(x) = \sum_i {{c_i}}\,{{k}}(x, x_i)$ with the RBF kernel $k(x, x') = \exp(-{{\gamma}}\|x - x'\|^2)$ and fits its weights by

$${{c}} = ({{K}} + {{\lambda I}})^{-1}y, \qquad {{K}}_{ij} = k(x_i, x_j),$$

where $K$ is the matrix of kernel values between all pairs of training photos and $\lambda$ is the same penalty as $\alpha$ above, which the code calls `alpha`. The matrix $K$ is as large as the number of training photos and not as large as the number of features, and the kernel is the inner product of two photos in a feature space that I never build, which is the kernel trick. The model predicts the calories of a photo as a weighted mix of the training photos that look most similar to it, so it can bend where a straight line cannot. A large $\gamma$ makes the model look only at close neighbours. The code subtracts the mean of the training labels first, because kernel ridge has no intercept. A clear gain over ridge would mean that the relation between embedding and calories is not linear.

PCA followed by ridge tests whether a few directions are enough. After standardizing, it projects each embedding onto its 16 directions of largest variance, $z = {{W_{16}}}^\top(x - \mu)$, where the columns of $W_{16}$ are the top 16 eigenvectors of the covariance matrix $\Sigma = \frac{1}{n}\sum_i (x_i - \mu)(x_i - \mu)^\top$ of the training embeddings, and each eigenvalue says how much the photos vary along its direction. I fixed the 16 components in advance and did not tune them, and only the ridge penalty is chosen by cross validation. The 16 components keep the directions in which my photos differ the most and drop the rest. If it matched plain ridge, most of the embedding would be redundant, and if it was worse, the directions of small variance would matter.

Each penalty, and $\gamma$ for the kernel, which is one of four multiples of $1/d$ for an embedding of size $d$, is chosen by an inner grouped 3 fold cross validation on the training folds only, so the outer test fold never helps choose the hyperparameters, and otherwise the reported error would be optimistic. The outer loop is grouped 5 fold cross validation repeated with 5 fold assignments. I train the student on the embeddings of the full photo, the cutout and the background, so the student repeats the condition experiment.

I report the mean absolute error in kcal, because a reader can feel it as the average miss per meal, and because it is less dominated than the root mean squared error by the few very large plates,

$$\mathrm{MAE} = \frac{1}{n}\sum_i |{{y_i}} - {{\hat y_i}}|,$$

where $y_i$ is the Gemini label of photo $i$ and $\hat y_i$ is the prediction of the student for the same photo, so the equation takes the miss in kcal on each of my $n$ photos and averages it. To know whether the student learns anything about the photo, I compare it with four baselines. These are a mean guess, a ridge on my hand labels for setting and container, a ridge on the food area from the mask, and the DINOv2 ridge refit on shuffled labels.

![student](nut/figs/student_mae.png)

Figure 5. Mean absolute error of each student against the Gemini 3 Flash label, with the standard deviation over fold assignments. The dashed line is the mean guess and the dotted line the run to run gap of Gemini.

![final](nut/figs/final_perf.png)

Figure 6. Held out predictions of the DINOv2 kernel ridge against the Gemini 3 Flash label, averaged over the five fold assignments, on log axes.

Table 2 reports the mean absolute error of each fold assignment, averaged over the five assignments. The paired differences and their intervals below instead use the prediction averaged over the five assignments, which has a slightly lower error, for example 246 kcal for DINOv2 ridge.

| Model | What it is | Full photo | Cutout | Background |
|---|---|---|---|---|
| Mean guess | Predicts the average training label for every photo | 336 | | |
| Shuffled labels | DINOv2 ridge fit on randomly permuted labels | 335 | | |
| Hand labels | Ridge on my setting and container labels | 348 | | |
| Food area | Ridge on the share of the photo covered by the food mask | 337 | | |
| CLIP ridge | Linear ridge on the CLIP embedding | 269 | 296 | 297 |
| DINOv2 ridge | Linear ridge on the DINOv2 embedding | 255 | 294 | 304 |
| DINOv2 kernel ridge | RBF kernel ridge on the DINOv2 embedding | 245 | 278 | 291 |
| ResNet50 ridge | Linear ridge on the ResNet50 embedding | 260 | 289 | 263 |
| DINOv2 PCA ridge | Ridge on the first 16 principal components of DINOv2 | 267 | 311 | 329 |

Table 2. Mean absolute error in kcal against the Gemini 3 Flash label on 134 photos.

The students remove about a quarter of the error of the mean guess. The mean guess misses the Gemini label by 336 kcal, and the linear ridges reach 255 kcal on DINOv2, 260 on ResNet50 and 269 on CLIP. The paired gain of DINOv2 ridge over the mean guess is 89 kcal (39 to 141), and the shuffled label model scores 335 kcal, so the gain is not an artifact of the pipeline. The three encoders perform similarly. DINOv2 has the lowest error, but its paired differences against ResNet50 (−9 kcal, −42 to 23) and CLIP (−14 kcal, −50 to 23) include zero.

Figure 5 compares the students and Figure 6 shows the final performance of the best one, the DINOv2 kernel ridge. Its held out predictions follow the Gemini labels with a Pearson correlation of 0.81 on the log scale, which checks the order and spacing of meals apart from any offset, and a mean absolute error of 236 kcal, but they are compressed toward the middle, so the largest meals are underestimated and the smallest are overestimated. The best student remains far from the run to run gap of Gemini, because two runs of Gemini 3 Flash differ by 92 kcal on average.

The kernel against the linear ridge is the comparison of model flexibility. On DINOv2 the RBF kernel ridge reaches 245 kcal against 255, a gain of 10 kcal (0.4 to 21), so a model that can bend gains a little. Reducing the embedding to 16 principal components before the ridge changed the error by at most 3.4 kcal in its favor and was usually worse, which suggests that the directions of largest variance in the embeddings are not the directions that matter for calories.

The hand labels and the food area alone do not beat the mean guess, at 348 and 337 kcal. Yet a ridge on the ResNet50 embedding of the background version reaches 263 kcal, a gain of 76 kcal over the mean guess (29 to 124). For DINOv2 the full photo beats the cutout by 43 kcal (14 to 71) and the background by 50 kcal (16 to 85). The student thus behaves like Gemini. The food carries most of the signal, but the scene with the food outline carries a large part of it, and that part is not captured by my coarse labels or by the area of the food.

Figure 7 shows how the error of the DINOv2 ridge changes with the number of training photos. The curve uses the ridge penalty chosen on all 134 photos, so it is illustrative. With 21 training photos the training error is 80 kcal and the held out error 312 kcal, and with 107 photos the two are 107 and 253 kcal. The held out error is still falling at the full training size, and the gap to the training error suggests that the student is limited by the number of photos more than by the flexibility of the model.

Some photos of the same plate taken one or two minutes apart still fall into different groups, so the notebook also merges all photos taken within 30 minutes, which gives 103 groups for the 134 photos, with the 8 photos that have no time left as they were. This moves the DINOv2 ridge from 255.2 to 257.2 kcal and the kernel ridge from 245.2 to 248.8 kcal, so the leak inflates the student by only 2 to 4 kcal.

![learning curve](nut/figs/learning_curve.png)

Figure 7. Learning curve of the DINOv2 ridge on grouped folds.

![occlusion](nut/figs/occlusion.png)

Figure 8. Occlusion maps of the DINOv2 ridge for four photos. Red cells raise the predicted kcal, so greying them lowers the prediction, and blue cells lower it.

## Where the Student Looks

The background results leave open whether the student looks at the food at all. An occlusion map can check this without opening the model (Zeiler and Fergus, 2014). I refit the DINOv2 ridge on all 134 photos, paint each cell of a 7 by 7 grid grey, embed the photo again and record the drop $\Delta_g$ in the predicted log kcal. A cell that matters for the prediction gives a large drop. To summarize a map I define the food attribution ratio

$$\mathrm{FAR} = \frac{\sum_g {{|\Delta_g|}}\, {{f_g}} \,/\, \sum_g {{|\Delta_g|}}}{\frac{1}{G}\sum_g {{f_g}}},$$

where $f_g$ is the share of food pixels in cell $g$ from the SAM mask. On one of my photos, $|\Delta_g|$ is how much the prediction of the student drops when I grey out cell $g$, so the numerator is the food share of the cells that the student cares about and the denominator is the food share of an average cell. A ratio of 1 means the sensitivity is spread like the food area, and a ratio above 1 means it concentrates on the food. A student that relied on the table would give a ratio below 1. The median ratio was 1.63 (interquartile range 1.38 to 1.90), and it was above 1 for 96% of the photos. The student looks at the food more than its area would suggest, so the background result does not mean that the student ignores the food. It suggests that the scene around a meal is correlated with how large Gemini estimates the meal to be. Figure 8 shows four examples.

The largest student errors are shared spreads, such as a multi course Italian dinner that Gemini 3 Flash labeled at 4,040 kcal, four double cheeseburgers at 3,115 kcal and a Japanese dinner spread at 3,090 kcal. A photo cannot say how much of a shared table one person ate, and the student cannot learn these rare large values from a few examples, so it pulls them toward the mean and its error correlates with the label at −0.52 in Spearman rank.

## Discussion

A free local model can learn part of the Gemini label from my meal photos. A ridge regression on DINOv2 embeddings removes about a quarter of the error of a mean guess, from 336 to 255 kcal, and the RBF kernel brings it to 245 kcal, a gain of 10 kcal (0.4 to 21), while reducing the embedding to 16 principal components did not help. The student behaves like Gemini. It looks at the food more than the area of the food would suggest, with a food attribution ratio of 1.63, but it also uses the scene, because a ridge on the ResNet50 embedding of the background version still reaches 263 kcal. It stays far above the run to run gap of its teacher, which is 92 kcal, and its largest errors are shared tables that a photo cannot size. The learning curve is still falling at the full training size, so more photos would help more than a more flexible model.

On my photos Gemini 3 Flash is very consistent with itself, with a calorie concordance of 0.961 between runs, and this is the property that matters for this use, while it agrees with a sibling model only at 0.769 and the published error is about 81 kcal on easy overhead plates as a best case, so the absolute level of any label should not be trusted. When the food is cut out, the label keeps about two thirds of its variance and drops by about a tenth. When the food is painted out, the scene and the outline of the food still keep about a quarter, so Gemini uses the food first and the context second, and its estimate of a meal partly reflects where and how it was photographed. The oak tray did not act as a calorie shortcut in the labels. With the food painted out, oak tray photos got a median label of 617 kcal against 680 for the other photos.

The warp toward the Nutrition5k view did not work. Its effect on mass was a median of 2% and unrelated to the tilt, and its agreement with the full photo was lower, although the interval includes zero. A flat affine warp fixes the shape of the plate but not the depth of the food, which is what an angled photo hides. A real fix would need a depth estimate or a second photo, which is what the depth camera of Nutrition5k provided and what my phone archive lacks.

I know one of these meals well. It was a Costco steak that I cooked myself in oil, about one and a half sweet potatoes roasted, and a small amount of salad. Gemini 3 Flash estimated 831 kcal, the mean of its two runs of 830 and 832. From knowing the meal, I judge that this estimate looks fairly close and plausible for that plate.

![steak-dinner](nut/figs/IMG_9763.jpg)

Figure 9. My steak dinner, which Gemini 3 Flash estimated at 831 kcal.

A free local estimate from a meal photo is possible, but only a partial one. It improves on a mean guess, and it stays far above the run to run gap of its teacher. Four limitations bound how far this goes. First, there is no weighed ground truth, so everything measures agreement with Gemini, and a bias shared by both Gemini models would be invisible. Second, the background version keeps the outline of the food, so the quarter of the variance it keeps is an upper bound for the scene alone. Third, the sample is small, with 134 photos in the condition analysis and 77 warped, so the intervals are wide. Fourth, the segmentation is itself a model and failed on 7 photos, which I removed by eye.

## AI Statement

I used AI tools to help with formatting the paper and the PDF export, and with editing the wording. The data, analysis choices and results are my own.

## References

* Sterling, S. et al. (2026). Vision Language Models for Image Based Dietary Assessment. A Benchmark of Accuracy, Cost, and Prompt Strategies Across Ten Models. bioRxiv, doi 10.64898/2026.07.26.740845.
* Mu, Y., Sun, J. and He, J. (2025). Benchmarking and Improving Foundation Model Dietary Estimates from Meal Images. ACM BCB 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC13401436/
* Thames, Q. et al. (2021). Nutrition5k. Towards Automatic Nutritional Understanding of Generic Food. CVPR.
* Liu, S. et al. (2023). Grounding DINO. Marrying DINO with Grounded Pre Training for Open Set Object Detection. arXiv 2303.05499.
* Kirillov, A. et al. (2023). Segment Anything. ICCV.
* Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML.
* Oquab, M. et al. (2023). DINOv2. Learning Robust Visual Features without Supervision. arXiv 2304.07193.
* He, K. et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
* Lin, L. (1989). A Concordance Correlation Coefficient to Evaluate Reproducibility. Biometrics 45, 255 to 268.
* Zeiler, M. and Fergus, R. (2014). Visualizing and Understanding Convolutional Networks. ECCV.
* Google (2026). Gemini API documentation, Gemini 3 developer guide and pricing. https://ai.google.dev/gemini-api/docs
* Pedregosa, F. et al. (2011). Scikit learn. Machine Learning in Python. JMLR 12, 2825 to 2830.
* Hugging Face Transformers (https://huggingface.co/docs/transformers), OpenCLIP (https://github.com/mlfoundations/open_clip) and timm (https://github.com/huggingface/pytorch-image-models), documentation for loading the pretrained models.
