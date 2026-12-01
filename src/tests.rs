use super::*;

#[test]
fn validation_rejects_empty_malformed_nonfinite_and_oversized_buffers() {
    let limits = wgpu::Limits::default();
    for image in [
        Image::new(vec![], 0, 0),
        Image::new(vec![0.0], 2, 2),
        Image::new(vec![f32::NAN], 1, 1),
        Image::new(vec![f32::INFINITY], 1, 1),
    ] {
        assert!(validate_image(&image, &limits).is_err());
    }
    let small = wgpu::Limits {
        max_storage_buffer_binding_size: 8,
        ..limits
    };
    assert!(validate_image(&Image::new(vec![0.0; 4], 2, 2), &small).is_err());
    validate_image(&Image::new(vec![0.0], 1, 1), &small).unwrap();
}

#[test]
#[ignore = "Requires a GPU; run explicitly on the target machine."]
fn gpu_scores_match_cpu_for_dimension_changes_and_partial_workgroups() {
    let mut matcher = TemplateMatcher::try_new().unwrap();
    eprintln!("GPU: {}", matcher.adapter_name());
    for (width, height, tw, th) in [
        (21_u32, 20_u32, 3_u32, 4_u32),
        (25, 19, 3, 4),
        (26, 21, 4, 3),
    ] {
        let input: Vec<f32> = (0..width * height)
            .map(|i| ((i * 7 + 3) % 29) as f32 / 28.0)
            .collect();
        let template: Vec<f32> = (0..tw * th)
            .map(|i| ((i * 11 + 5) % 23) as f32 / 22.0)
            .collect();
        for method in [
            MatchTemplateMethod::SumOfSquaredDifferences,
            MatchTemplateMethod::SumOfAbsoluteDifferences,
        ] {
            matcher
                .try_match_template(
                    Image::new(input.as_slice(), width, height),
                    Image::new(template.as_slice(), tw, th),
                    method,
                )
                .unwrap();
            assert!(matcher
                .try_match_template(
                    Image::new(input.as_slice(), width, height),
                    Image::new(template.as_slice(), tw, th),
                    method
                )
                .is_err());
            let scores = matcher.try_wait_for_result().unwrap().unwrap();
            assert_eq!(
                (scores.width, scores.height),
                (width - tw + 1, height - th + 1)
            );
            for y in 0..scores.height {
                for x in 0..scores.width {
                    let mut expected = 0.0_f64;
                    for ty in 0..th {
                        for tx in 0..tw {
                            let diff = f64::from(input[((y + ty) * width + x + tx) as usize])
                                - f64::from(template[(ty * tw + tx) as usize]);
                            expected += match method {
                                MatchTemplateMethod::SumOfSquaredDifferences => diff.powi(2),
                                MatchTemplateMethod::SumOfAbsoluteDifferences => diff.abs(),
                            };
                        }
                    }
                    let actual = f64::from(scores.data[(y * scores.width + x) as usize]);
                    assert!(
                        (actual - expected).abs() < 1e-4,
                        "Incorrect score at ({x}, {y}): {actual} vs {expected}"
                    );
                }
            }
            assert!(matcher.poll_result().unwrap().is_none());
        }
    }
    let (sender, receiver) = mpsc::channel();
    sender.send(Err(wgpu::BufferAsyncError)).unwrap();
    matcher.readback = Some(receiver);
    matcher.matching_ongoing = true;
    assert!(matcher
        .poll_result()
        .unwrap_err()
        .to_string()
        .contains("readback failed"));
    *matcher.device_error.lock().unwrap() = Some("Injected device loss".into());
    assert!(matcher
        .poll_result()
        .unwrap_err()
        .to_string()
        .contains("device failed"));
}
