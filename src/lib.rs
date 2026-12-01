//! GPU-accelerated template matching.
//!
//! Faster alternative to [imageproc::template_matching](https://docs.rs/imageproc/latest/imageproc/template_matching/index.html).

#![deny(clippy::all)]

use std::{
    borrow::Cow,
    fmt,
    mem::size_of,
    sync::{mpsc, Arc, Mutex},
};
use wgpu::util::DeviceExt;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum MatchTemplateMethod {
    SumOfAbsoluteDifferences,
    SumOfSquaredDifferences,
}

/// A validation, initialization, device, or readback failure.
#[derive(Debug, Clone)]
pub struct MatchError(pub String);

impl fmt::Display for MatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for MatchError {}

fn validate_image(image: &Image<'_>, limits: &wgpu::Limits) -> Result<(), MatchError> {
    let length = u64::from(image.width) * u64::from(image.height);
    if length == 0 || length != image.data.len() as u64 || length > u64::from(u32::MAX) {
        return Err(MatchError(
            "Invalid image dimensions or data length.".into(),
        ));
    }
    let bytes = length * size_of::<f32>() as u64;
    if bytes > limits.max_buffer_size || bytes > limits.max_storage_buffer_binding_size {
        return Err(MatchError("Image exceeds GPU buffer limits.".into()));
    }
    if image.data.iter().any(|value| !value.is_finite()) {
        return Err(MatchError("Image contains non-finite pixels.".into()));
    }
    Ok(())
}

/// Slides a template over the input and scores the match at each point using the requested method.
///
/// This is a shorthand for:
/// ```ignore
/// let mut matcher = TemplateMatcher::new();
/// matcher.match_template(input, template, method);
/// matcher.wait_for_result().unwrap()
/// ```
/// You can use  [find_extremes] to find minimum and maximum values, and their locations in the result image.
pub fn match_template<'a>(
    input: impl Into<Image<'a>>,
    template: impl Into<Image<'a>>,
    method: MatchTemplateMethod,
) -> Image<'static> {
    let mut matcher = TemplateMatcher::new();
    matcher.match_template(input, template, method);
    matcher.wait_for_result().unwrap()
}

/// Finds the smallest and largest values and their locations in an image.
pub fn find_extremes(input: &Image<'_>) -> Extremes {
    let mut min_value = f32::MAX;
    let mut min_value_location = (0, 0);
    let mut max_value = f32::MIN;
    let mut max_value_location = (0, 0);

    for y in 0..input.height {
        for x in 0..input.width {
            let idx = (y * input.width) + x;
            let value = input.data[idx as usize];

            if value < min_value {
                min_value = value;
                min_value_location = (x, y);
            }

            if value > max_value {
                max_value = value;
                max_value_location = (x, y);
            }
        }
    }

    Extremes {
        min_value,
        max_value,
        min_value_location,
        max_value_location,
    }
}

#[derive(Debug)]
pub struct Image<'a> {
    pub data: Cow<'a, [f32]>,
    pub width: u32,
    pub height: u32,
}

impl<'a> Image<'a> {
    pub fn new(data: impl Into<Cow<'a, [f32]>>, width: u32, height: u32) -> Self {
        Self {
            data: data.into(),
            width,
            height,
        }
    }
}

#[cfg(feature = "image")]
impl<'a> From<&'a image::ImageBuffer<image::Luma<f32>, Vec<f32>>> for Image<'a> {
    fn from(img: &'a image::ImageBuffer<image::Luma<f32>, Vec<f32>>) -> Self {
        Self {
            data: Cow::Borrowed(img),
            width: img.width(),
            height: img.height(),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Extremes {
    pub min_value: f32,
    pub max_value: f32,
    pub min_value_location: (u32, u32),
    pub max_value_location: (u32, u32),
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ShaderUniforms {
    input_width: u32,
    input_height: u32,
    template_width: u32,
    template_height: u32,
}

pub struct TemplateMatcher {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    shader: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,

    last_pipeline: Option<wgpu::ComputePipeline>,
    last_method: Option<MatchTemplateMethod>,

    last_input_size: (u32, u32),
    last_template_size: (u32, u32),
    last_result_size: (u32, u32),

    uniform_buffer: wgpu::Buffer,
    input_buffer: Option<wgpu::Buffer>,
    template_buffer: Option<wgpu::Buffer>,
    result_buffer: Option<wgpu::Buffer>,
    staging_buffer: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,

    matching_ongoing: bool,
    readback: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    device_error: Arc<Mutex<Option<String>>>,
}

impl Default for TemplateMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl TemplateMatcher {
    pub fn new() -> Self {
        Self::try_new().expect("GPU matcher initialization failed")
    }

    /// Creates a matcher without panicking on adapter or device failures.
    pub fn try_new() -> Result<Self, MatchError> {
        std::panic::catch_unwind(Self::create)
            .map_err(|_| MatchError("GPU matcher initialization failed unexpectedly.".into()))?
    }

    fn create() -> Result<Self, MatchError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = pollster::block_on(async {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                })
                .await
                .map_err(|error| {
                    MatchError(format!("No compatible GPU adapter is available: {error}"))
                })
        })?;

        if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            return Err(MatchError("No hardware GPU adapter is available.".into()));
        }

        let (device, queue) = pollster::block_on(async {
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                })
                .await
                .map_err(|error| MatchError(format!("GPU device request failed: {error}")))
        })?;

        let device_error = Arc::new(Mutex::new(None));
        let errors = device_error.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            *errors
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error.to_string());
        }));
        let errors = device_error.clone();
        device.set_device_lost_callback(move |reason, message| {
            *errors
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                Some(format!("Device lost ({reason:?}): {message}"));
        });

        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/matching.wgsl"));

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform_buffer"),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            size: size_of::<ShaderUniforms>() as _,
            mapped_at_creation: false,
        });

        if let Some(error) = device_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            return Err(MatchError(format!("GPU initialization failed: {error}")));
        }

        Ok(Self {
            _instance: instance,
            adapter,
            device,
            queue,
            shader,
            pipeline_layout,
            bind_group_layout,
            last_pipeline: None,
            last_method: None,
            last_input_size: (0, 0),
            last_template_size: (0, 0),
            last_result_size: (0, 0),
            uniform_buffer,
            input_buffer: None,
            template_buffer: None,
            result_buffer: None,
            staging_buffer: None,
            bind_group: None,
            matching_ongoing: false,
            readback: None,
            device_error,
        })
    }

    pub fn adapter_name(&self) -> String {
        self.adapter.get_info().name
    }

    fn check_device(&self) -> Result<(), MatchError> {
        match self
            .device_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            Some(error) => Err(MatchError(format!("GPU device failed: {error}"))),
            None => Ok(()),
        }
    }

    /// Polls once without blocking. None means idle or a result is still pending.
    /// Readback errors are returned rather than replaced with zero-valued scores.
    pub fn poll_result(&mut self) -> Result<Option<Image<'static>>, MatchError> {
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|error| MatchError(format!("GPU polling failed: {error}")))?;
        self.check_device()?;
        let Some(receiver) = &self.readback else {
            return Ok(None);
        };
        let outcome = match receiver.try_recv() {
            Ok(outcome) => outcome,
            Err(mpsc::TryRecvError::Empty) => return Ok(None),
            Err(mpsc::TryRecvError::Disconnected) => {
                self.matching_ongoing = false;
                self.readback = None;
                return Err(MatchError("GPU readback callback disconnected.".into()));
            }
        };
        self.readback = None;
        self.matching_ongoing = false;
        outcome.map_err(|error| MatchError(format!("GPU readback failed: {error}")))?;
        let staging = self.staging_buffer.as_ref().unwrap();
        let mapping = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|error| MatchError(format!("GPU mapped range failed: {error}")))?;
        let data: Vec<f32> = bytemuck::cast_slice(&mapping).to_vec();
        drop(mapping);
        staging.unmap();
        if data.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return Err(MatchError("GPU returned invalid difference scores.".into()));
        }
        Ok(Some(Image::new(
            data,
            self.last_result_size.0,
            self.last_result_size.1,
        )))
    }

    /// Waits for the latest [match_template] execution and returns the result.
    /// Returns [None] if no matching was started.
    pub fn wait_for_result(&mut self) -> Option<Image<'static>> {
        self.try_wait_for_result().expect("GPU matching failed")
    }

    pub fn try_wait_for_result(&mut self) -> Result<Option<Image<'static>>, MatchError> {
        if !self.matching_ongoing {
            return Ok(None);
        }
        loop {
            if let Some(result) = self.poll_result()? {
                return Ok(Some(result));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Slides a template over the input and scores the match at each point using the requested method.
    /// To get the result of the matching, call [wait_for_result].
    pub fn match_template<'a>(
        &mut self,
        input: impl Into<Image<'a>>,
        template: impl Into<Image<'a>>,
        method: MatchTemplateMethod,
    ) {
        if self.matching_ongoing {
            // Discard previous result if not collected.
            self.wait_for_result();
        }
        self.try_match_template(input, template, method)
            .expect("GPU matching submission failed");
    }

    /// Submits a match, rejecting overlapping jobs and invalid inputs.
    pub fn try_match_template<'a>(
        &mut self,
        input: impl Into<Image<'a>>,
        template: impl Into<Image<'a>>,
        method: MatchTemplateMethod,
    ) -> Result<(), MatchError> {
        self.check_device()?;
        if self.matching_ongoing {
            return Err(MatchError("A GPU match is already pending.".into()));
        }
        let input = input.into();
        let template = template.into();
        let limits = self.device.limits();
        validate_image(&input, &limits)?;
        validate_image(&template, &limits)?;
        if template.width > input.width || template.height > input.height {
            return Err(MatchError(
                "Template is larger than the input image.".into(),
            ));
        }
        let result_width = input.width - template.width + 1;
        let result_height = input.height - template.height + 1;
        if result_width.div_ceil(16) > limits.max_compute_workgroups_per_dimension
            || result_height.div_ceil(16) > limits.max_compute_workgroups_per_dimension
        {
            return Err(MatchError("Match exceeds GPU dispatch limits.".into()));
        }

        if self.last_pipeline.is_none() || self.last_method != Some(method) {
            self.last_method = Some(method);

            let entry_point = match method {
                MatchTemplateMethod::SumOfAbsoluteDifferences => "main_sad",
                MatchTemplateMethod::SumOfSquaredDifferences => "main_ssd",
            };

            self.last_pipeline = Some(self.device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: Some(&self.pipeline_layout),
                    module: &self.shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
        }

        let mut buffers_changed = false;

        let input_size = (input.width, input.height);
        if let Some(buffer) = self
            .input_buffer
            .as_ref()
            .filter(|_| self.last_input_size == input_size)
        {
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&input.data));
        } else {
            buffers_changed = true;

            self.last_input_size = input_size;

            self.input_buffer = Some(self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("input_buffer"),
                    contents: bytemuck::cast_slice(&input.data),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                },
            ));
        }

        let template_size = (template.width, template.height);
        if buffers_changed
            || self.template_buffer.is_none()
            || self.last_template_size != template_size
        {
            self.queue.write_buffer(
                &self.uniform_buffer,
                0,
                bytemuck::cast_slice(&[ShaderUniforms {
                    input_width: input.width,
                    input_height: input.height,
                    template_width: template.width,
                    template_height: template.height,
                }]),
            );
        }
        if let Some(buffer) = self
            .template_buffer
            .as_ref()
            .filter(|_| self.last_template_size == template_size)
        {
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&template.data));
        } else {
            buffers_changed = true;

            self.last_template_size = template_size;

            self.template_buffer = Some(self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("template_buffer"),
                    contents: bytemuck::cast_slice(&template.data),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                },
            ));
        }

        let result_buf_size =
            u64::from(result_width) * u64::from(result_height) * size_of::<f32>() as u64;

        if buffers_changed {
            self.last_result_size = (result_width, result_height);

            self.result_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("result_buffer"),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                size: result_buf_size,
                mapped_at_creation: false,
            }));

            self.staging_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging_buffer"),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                size: result_buf_size,
                mapped_at_creation: false,
            }));

            self.bind_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.input_buffer.as_ref().unwrap().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.template_buffer.as_ref().unwrap().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.result_buffer.as_ref().unwrap().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                ],
            }));
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("encoder"),
            });

        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compute_pass"),
                ..Default::default()
            });
            compute_pass.set_pipeline(self.last_pipeline.as_ref().unwrap());
            compute_pass.set_bind_group(0, self.bind_group.as_ref().unwrap(), &[]);
            compute_pass.dispatch_workgroups(
                result_width.div_ceil(16),
                result_height.div_ceil(16),
                1,
            );
        }

        encoder.copy_buffer_to_buffer(
            self.result_buffer.as_ref().unwrap(),
            0,
            self.staging_buffer.as_ref().unwrap(),
            0,
            result_buf_size,
        );

        self.queue.submit(std::iter::once(encoder.finish()));
        self.check_device()?;
        let (sender, receiver) = mpsc::channel();
        self.staging_buffer.as_ref().unwrap().slice(..).map_async(
            wgpu::MapMode::Read,
            move |outcome| {
                let _ = sender.send(outcome);
            },
        );
        self.readback = Some(receiver);
        self.matching_ongoing = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
