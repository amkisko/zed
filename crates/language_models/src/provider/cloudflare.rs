
use anyhow::{Context as _, Result};
use collections::BTreeMap;
use credentials_provider::CredentialsProvider;
use futures::{future::BoxFuture, FutureExt, StreamExt};
use gpui::{AnyView, App, AsyncApp, Context, Entity, SharedString, Task, TaskExt, Window};
use http_client::{HttpClient, HttpClientError};
use language_model::{
    env_var, AuthenticateError, ConfigurationViewTargetAgent, EnvVar, IconOrSvg, LanguageModel,
    LanguageModelCompletionError, LanguageModelCompletionEvent, LanguageModelId, LanguageModelName,
    LanguageModelProvider, LanguageModelProviderId, LanguageModelProviderName,
    LanguageModelProviderState, LanguageModelRequest, LanguageModelToolChoice,
    LanguageModelToolSchemaFormat, RateLimiter,
};
use open_ai::{
    responses::{stream_response, Request as ResponseRequest, StreamEvent as ResponsesStreamEvent},
    stream_completion, ResponseStreamEvent,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
pub use settings::{CloudflareAvailableModel as AvailableModel, CloudflareModelCapabilities};
use settings::{Settings, SettingsStore};
use std::sync::{Arc, LazyLock};
use ui::{prelude::*, ButtonLink, ConfiguredApiCard, List, ListBulletItem};
use ui_input::InputField;
use util::ResultExt;

use language_model::ApiKeyState;

use crate::provider::open_ai::{
    into_open_ai, into_open_ai_response, OpenAiEventMapper, OpenAiResponseEventMapper,
};

const PROVIDER_ID: LanguageModelProviderId = language_model::CLOUDFLARE_PROVIDER_ID;
const PROVIDER_NAME: LanguageModelProviderName = language_model::CLOUDFLARE_PROVIDER_NAME;

const API_KEY_ENV_VAR_NAME: &str = "CLOUDFLARE_API_TOKEN";
const ACCOUNT_ID_ENV_VAR_NAME: &str = "CLOUDFLARE_ACCOUNT_ID";
static API_KEY_ENV_VAR: LazyLock<EnvVar> = env_var!(API_KEY_ENV_VAR_NAME);
static ACCOUNT_ID_ENV_VAR: LazyLock<EnvVar> = env_var!(ACCOUNT_ID_ENV_VAR_NAME);

#[derive(Default, Clone, Debug, PartialEq)]
pub struct CloudflareSettings {
    pub account_id: String,
    pub api_url: String,
    pub available_models: Vec<AvailableModel>,
}

const DEFAULT_MODEL_NAME: &str = "@cf/meta/llama-3.1-8b-instruct";

#[derive(Debug, Deserialize)]
struct CloudflareModelsResponse {
    success: bool,
    result: Vec<CloudflareModelInfo>,
    errors: Vec<serde_json::Value>,
    messages: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct CloudflareModelInfo {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    task: Option<CloudflareModelTask>,
    #[serde(default)]
    max_tokens: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CloudflareModelTask {
    #[serde(rename = "text-generation")]
    TextGeneration,
    #[serde(rename = "text-embeddings")]
    TextEmbeddings,
    #[serde(rename = "text-to-image")]
    TextToImage,
    #[serde(rename = "image-to-image")]
    ImageToImage,
    #[serde(rename = "image-to-video")]
    ImageToVideo,
    #[serde(rename = "text-to-speech")]
    TextToSpeech,
    #[serde(rename = "image-classification")]
    ImageClassification,
    #[serde(rename = "object-detection")]
    ObjectDetection,
    #[serde(rename = "translation")]
    Translation,
    #[serde(rename = "automatic-speech-recognition")]
    AutomaticSpeechRecognition,
}

pub struct CloudflareLanguageModelProvider {
    http_client: Arc<dyn HttpClient>,
    state: Entity<State>,
}

pub struct State {
    api_key_state: ApiKeyState,
    credentials_provider: Arc<dyn CredentialsProvider>,
    http_client: Arc<dyn HttpClient>,
    fetched_models: Option<Vec<AvailableModel>>,
    fetch_models_task: Option<Task<Result<Vec<AvailableModel>>>>,
}

impl State {
    fn is_authenticated(&self) -> bool {
        self.api_key_state.has_key()
    }

    fn is_fetching_models(&self) -> bool {
        self.fetch_models_task.is_some()
    }

    fn get_fetched_models(&self) -> Option<&Vec<AvailableModel>> {
        self.fetched_models.as_ref()
    }

    fn set_api_key(&mut self, api_key: Option<String>, cx: &mut Context<Self>) -> Task<Result<()>> {
        let credentials_provider = self.credentials_provider.clone();
        let api_url = CloudflareLanguageModelProvider::api_url(cx);
        self.api_key_state.store(
            api_url,
            api_key,
            |this| &mut this.api_key_state,
            credentials_provider,
            cx,
        )
    }

    fn authenticate(&mut self, cx: &mut Context<Self>) -> Task<Result<(), AuthenticateError>> {
        let credentials_provider = self.credentials_provider.clone();
        let api_url = CloudflareLanguageModelProvider::api_url(cx);
        let task = self.api_key_state.load_if_needed(
            api_url,
            |this| &mut this.api_key_state,
            credentials_provider,
            cx,
        );
        
        // Trigger model fetching after authentication
        let weak_state = cx.entity().downgrade();
        cx.spawn(async move |_, cx| {
            let _ = task.await;
            if let Some(state) = weak_state.upgrade() {
                state.update(cx, |state, cx| {
                    state.fetch_models(cx);
                });
            }
        }).detach();
        
        task
    }

    fn fetch_models(&mut self, cx: &mut Context<Self>) {
        if self.is_fetching_models() || self.fetched_models.is_some() {
            return;
        }

        let account_id = CloudflareLanguageModelProvider::account_id(cx);
        if account_id.is_empty() {
            return;
        }

        let (api_key, api_url) = {
            let api_url = CloudflareLanguageModelProvider::api_url(cx);
            let api_key = self.api_key_state.key(&api_url);
            (api_key, api_url)
        };

        let Some(api_key) = api_key else {
            return;
        };

        let http_client = self.http_client.clone();
        let task = cx.spawn(async move |_, cx| {
            // Use AI Gateway API endpoint for listing models
            let models_url = format!(
                "https://api.cloudflare.com/client/v4/accounts/{}/ai_gateway/models",
                account_id
            );
            let response = http_client
                .get(&models_url, "text/plain", cx)
                .await;

            let response = match response {
                Ok(response) => response,
                Err(e) => {
                    log::error!("Failed to fetch Cloudflare models: {:?}", e);
                    return Ok(vec![]);
                }
            };

            let body = response.body().to_vec();
            let response: CloudflareModelsResponse = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => {
                    log::error!("Failed to parse Cloudflare models response: {:?}", e);
                    return Ok(vec![]);
                }
            };

            if !response.success {
                log::error!("Cloudflare models API returned success=false: {:?}", response.errors);
                return Ok(vec![]);
            }

            let models: Vec<AvailableModel> = response
                .result
                .into_iter()
                .filter(|model| {
                    // Only include text generation models
                    model
                        .task
                        .as_ref()
                        .map(|task| matches!(task, CloudflareModelTask::TextGeneration))
                        .unwrap_or(false)
                })
                .map(|model| AvailableModel {
                    name: model.name.clone(),
                    display_name: model.description.clone(),
                    max_tokens: model.max_tokens.unwrap_or(128_000),
                    max_output_tokens: Some(4_096),
                    capabilities: CloudflareModelCapabilities {
                        tools: true,
                        images: false,
                    },
                })
                .collect();

            log::info!("Fetched {} Cloudflare models", models.len());
            Ok(models)
        });

        // Handle task completion
        let weak_state = cx.entity().downgrade();
        cx.spawn(async move |_, cx| {
            if let Ok(models) = task.await {
                if let Some(state) = weak_state.upgrade() {
                    state.update(cx, |state, cx| {
                        state.fetched_models = Some(models);
                        state.fetch_models_task = None;
                        cx.notify();
                    });
                }
            }
        }).detach();

        self.fetch_models_task = Some(task);
    }
}

impl CloudflareLanguageModelProvider {
    pub fn new(
        http_client: Arc<dyn HttpClient>,
        credentials_provider: Arc<dyn CredentialsProvider>,
        cx: &mut App,
    ) -> Self {
        let http_client_clone = http_client.clone();
        let state = cx.new(|cx| {
            cx.observe_global::<SettingsStore>(|this: &mut State, cx| {
                let credentials_provider = this.credentials_provider.clone();
                let api_url = Self::api_url(cx);
                this.api_key_state.handle_url_change(
                    api_url,
                    |this| &mut this.api_key_state,
                    credentials_provider,
                    cx,
                );
                cx.notify();
            })
            .detach();
            State {
                api_key_state: ApiKeyState::new(Self::api_url(cx), (*API_KEY_ENV_VAR).clone()),
                credentials_provider,
                http_client: http_client_clone,
                fetched_models: None,
                fetch_models_task: None,
            }
        });

        Self { http_client, state }
    }

    fn create_language_model(&self, model: AvailableModel) -> Arc<dyn LanguageModel> {
        Arc::new(CloudflareLanguageModel {
            id: LanguageModelId::from(model.name.clone()),
            model,
            state: self.state.clone(),
            http_client: self.http_client.clone(),
            request_limiter: RateLimiter::new(4),
        })
    }

    fn settings(cx: &App) -> &CloudflareSettings {
        &crate::AllLanguageModelSettings::get_global(cx).cloudflare
    }

    fn account_id(cx: &App) -> String {
        let account_id = &Self::settings(cx).account_id;
        if account_id.is_empty() {
            if let Some(account_id) = (*ACCOUNT_ID_ENV_VAR).get() {
                account_id.to_string()
            } else {
                String::new()
            }
        } else {
            account_id.clone()
        }
    }

    fn api_url(cx: &App) -> SharedString {
        let account_id = Self::account_id(cx);
        let api_url = &Self::settings(cx).api_url;
        if !api_url.is_empty() {
            SharedString::new(api_url.as_str())
        } else if !account_id.is_empty() {
            SharedString::new(format!(
                "https://api.cloudflare.com/client/v4/accounts/{}/ai/v1",
                account_id
            )
            .as_str())
        } else {
            SharedString::new("https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1")
        }
    }
}

impl LanguageModelProviderState for CloudflareLanguageModelProvider {
    type ObservableEntity = State;

    fn observable_entity(&self) -> Option<Entity<Self::ObservableEntity>> {
        Some(self.state.clone())
    }
}

impl LanguageModelProvider for CloudflareLanguageModelProvider {
    fn id(&self) -> LanguageModelProviderId {
        PROVIDER_ID
    }

    fn name(&self) -> LanguageModelProviderName {
        PROVIDER_NAME
    }

    fn icon(&self) -> IconOrSvg {
        IconOrSvg::Icon(IconName::AiCloudflare)
    }

    fn default_model(&self, cx: &App) -> Option<Arc<dyn LanguageModel>> {
        let settings = Self::settings(cx);
        
        // Try to use the first available model from settings
        if let Some(model) = settings.available_models.first() {
            return Some(self.create_language_model(model.clone()));
        }
        
        // Try to use the first fetched model
        if let Some(fetched_models) = self.state.read(cx).get_fetched_models() {
            if let Some(model) = fetched_models.first() {
                return Some(self.create_language_model(model.clone()));
            }
        }
        
        // Use default
        Some(self.create_language_model(AvailableModel {
            name: DEFAULT_MODEL_NAME.to_string(),
            display_name: Some("Llama 3.1 8B Instruct".to_string()),
            max_tokens: 128_000,
            max_output_tokens: Some(4_096),
            capabilities: CloudflareModelCapabilities {
                tools: true,
                images: false,
            },
        }))
    }

    fn default_fast_model(&self, cx: &App) -> Option<Arc<dyn LanguageModel>> {
        self.default_model(cx)
    }

    fn provided_models(&self, cx: &App) -> Vec<Arc<dyn LanguageModel>> {
        let settings = Self::settings(cx);
        let mut models = settings.available_models.clone();

        // If no models configured, try to use fetched models
        if models.is_empty() {
            if let Some(fetched_models) = self.state.read(cx).get_fetched_models() {
                models = fetched_models.clone();
            }
        }

        // If still no models, add default
        if models.is_empty() {
            models.push(AvailableModel {
                name: DEFAULT_MODEL_NAME.to_string(),
                display_name: Some("Llama 3.1 8B Instruct".to_string()),
                max_tokens: 128_000,
                max_output_tokens: Some(4_096),
                capabilities: CloudflareModelCapabilities {
                    tools: true,
                    images: false,
                },
            });
        }

        models
            .into_iter()
            .map(|model| self.create_language_model(model))
            .collect()
    }

    fn is_authenticated(&self, cx: &App) -> bool {
        self.state.read(cx).is_authenticated()
    }

    fn authenticate(&self, cx: &mut App) -> Task<Result<(), AuthenticateError>> {
        self.state.update(cx, |state, cx| state.authenticate(cx))
    }

    fn configuration_view(
        &self,
        target_agent: language_model::ConfigurationViewTargetAgent,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyView {
        cx.new(|cx| ConfigurationView::new(self.state.clone(), target_agent, window, cx))
            .into()
    }

    fn reset_credentials(&self, cx: &mut App) -> Task<Result<()>> {
        self.state
            .update(cx, |state, cx| state.set_api_key(None, cx))
    }
}

pub struct CloudflareLanguageModel {
    id: LanguageModelId,
    model: AvailableModel,
    state: Entity<State>,
    http_client: Arc<dyn HttpClient>,
    request_limiter: RateLimiter,
}

impl CloudflareLanguageModel {
    fn stream_completion(
        &self,
        request: open_ai::Request,
        cx: &AsyncApp,
    ) -> BoxFuture<'static, Result<futures::stream::BoxStream<'static, Result<ResponseStreamEvent>>>>
    {
        let http_client = self.http_client.clone();

        let (api_key, api_url) = self.state.read_with(cx, |state, cx| {
            let api_url = CloudflareLanguageModelProvider::api_url(cx);
            (state.api_key_state.key(&api_url), api_url)
        });

        let future = self.request_limiter.stream(async move {
            let provider = PROVIDER_NAME;
            let Some(api_key) = api_key else {
                return Err(LanguageModelCompletionError::NoApiKey { provider });
            };
            let request = stream_completion(
                http_client.as_ref(),
                provider.0.as_str(),
                &api_url,
                &api_key,
                request,
            );
            let response = request.await?;
            Ok(response)
        });

        async move { Ok(future.await?.boxed()) }.boxed()
    }

    fn stream_response(
        &self,
        request: ResponseRequest,
        cx: &AsyncApp,
    ) -> BoxFuture<'static, Result<futures::stream::BoxStream<'static, Result<ResponsesStreamEvent>>>>
    {
        let http_client = self.http_client.clone();

        let (api_key, api_url) = self.state.read_with(cx, |state, cx| {
            let api_url = CloudflareLanguageModelProvider::api_url(cx);
            (state.api_key_state.key(&api_url), api_url)
        });

        let provider = PROVIDER_NAME;
        let future = self.request_limiter.stream(async move {
            let Some(api_key) = api_key else {
                return Err(LanguageModelCompletionError::NoApiKey { provider });
            };
            let request = stream_response(
                http_client.as_ref(),
                provider.0.as_str(),
                &api_url,
                &api_key,
                request,
            );
            let response = request.await?;
            Ok(response)
        });

        async move { Ok(future.await?.boxed()) }.boxed()
    }
}

impl LanguageModel for CloudflareLanguageModel {
    fn id(&self) -> LanguageModelId {
        self.id.clone()
    }

    fn name(&self) -> LanguageModelName {
        LanguageModelName::from(
            self.model
                .display_name
                .clone()
                .unwrap_or_else(|| self.model.name.clone()),
        )
    }

    fn provider_id(&self) -> LanguageModelProviderId {
        PROVIDER_ID
    }

    fn provider_name(&self) -> LanguageModelProviderName {
        PROVIDER_NAME
    }

    fn supports_tools(&self) -> bool {
        self.model.capabilities.tools
    }

    fn supports_images(&self) -> bool {
        self.model.capabilities.images
    }

    fn supports_tool_choice(&self, choice: LanguageModelToolChoice) -> bool {
        match choice {
            LanguageModelToolChoice::Auto => self.model.capabilities.tools,
            LanguageModelToolChoice::Any => self.model.capabilities.tools,
            LanguageModelToolChoice::None => true,
        }
    }

    fn tool_input_format(&self) -> LanguageModelToolSchemaFormat {
        LanguageModelToolSchemaFormat::JsonSchemaSubset
    }

    fn supports_streaming_tools(&self) -> bool {
        true
    }

    fn supports_split_token_display(&self) -> bool {
        true
    }

    fn telemetry_id(&self) -> String {
        format!("cloudflare/{}", self.model.name)
    }

    fn max_token_count(&self) -> u64 {
        self.model.max_tokens
    }

    fn max_output_tokens(&self) -> Option<u64> {
        self.model.max_output_tokens
    }

    fn stream_completion(
        &self,
        request: LanguageModelRequest,
        cx: &AsyncApp,
    ) -> BoxFuture<
        'static,
        Result<
            futures::stream::BoxStream<
                'static,
                Result<LanguageModelCompletionEvent, LanguageModelCompletionError>,
            >,
            LanguageModelCompletionError,
        >,
    > {
        let request = into_open_ai(
            request,
            &self.model.name,
            true,
            true,
            self.max_output_tokens(),
            None,
            false,
        );
        let completions = self.stream_completion(request, cx);
        async move {
            let mapper = OpenAiEventMapper::new();
            Ok(mapper.map_stream(completions.await?).boxed())
        }
        .boxed()
    }
}

struct ConfigurationView {
    account_id_editor: Entity<InputField>,
    api_key_editor: Entity<InputField>,
    state: Entity<State>,
    target_agent: language_model::ConfigurationViewTargetAgent,
    load_credentials_task: Option<Task<()>>,
}

impl ConfigurationView {
    fn new(
        state: Entity<State>,
        target_agent: language_model::ConfigurationViewTargetAgent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let account_id = CloudflareLanguageModelProvider::account_id(cx);
        let account_id_editor = cx.new(|cx| {
            InputField::new(window, cx, account_id.as_str()).set_placeholder("your-account-id")
        });

        let api_key_editor =
            cx.new(|cx| InputField::new(window, cx, "").set_placeholder("your-api-token"));

        cx.observe(&state, |_, _, cx| {
            cx.notify();
        })
        .detach();

        let load_credentials_task = Some(cx.spawn_in(window, {
            let state = state.clone();
            async move |this, cx| {
                if let Some(task) = Some(state.update(cx, |state, cx| state.authenticate(cx))) {
                    let _ = task.await;
                }
                this.update(cx, |this, cx| {
                    this.load_credentials_task = None;
                    cx.notify();
                })
                .log_err();
            }
        }));

        Self {
            account_id_editor,
            api_key_editor,
            state,
            target_agent,
            load_credentials_task,
        }
    }

    fn save_credentials(&mut self, _: &menu::Confirm, window: &mut Window, cx: &mut Context<Self>) {
        let account_id = self.account_id_editor.read(cx).text(cx).trim().to_string();
        let api_key = self.api_key_editor.read(cx).text(cx).trim().to_string();

        if account_id.is_empty() || api_key.is_empty() {
            return;
        }

        // Clear editors
        self.account_id_editor
            .update(cx, |editor, cx| editor.set_text("", window, cx));
        self.api_key_editor
            .update(cx, |editor, cx| editor.set_text("", window, cx));

        let state = self.state.clone();
        cx.spawn_in(window, async move |_, cx| {
            state
                .update(cx, |state, cx| state.set_api_key(Some(api_key), cx))
                .await
        })
        .detach_and_log_err(cx);
    }

    fn reset_credentials(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.account_id_editor
            .update(cx, |editor, cx| editor.set_text("", window, cx));
        self.api_key_editor
            .update(cx, |editor, cx| editor.set_text("", window, cx));

        let state = self.state.clone();
        cx.spawn_in(window, async move |_, cx| {
            state
                .update(cx, |state, cx| state.set_api_key(None, cx))
                .await
        })
        .detach_and_log_err(cx);
    }

    fn should_render_editor(&self, cx: &Context<Self>) -> bool {
        !self.state.read(cx).is_authenticated()
    }
}

impl Render for ConfigurationView {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let env_var_set = self.state.read(cx).api_key_state.is_from_env_var();
        let configured_card_label = if env_var_set {
            format!(
                "API token set in {} environment variable",
                API_KEY_ENV_VAR_NAME
            )
        } else {
            "API token configured".to_string()
        };

        if self.load_credentials_task.is_some() {
            div()
                .child(Label::new("Loading credentials..."))
                .into_any_element()
        } else if self.should_render_editor(cx) {
            v_flex()
                .size_full()
                .on_action(cx.listener(Self::save_credentials))
                .child(Label::new(format!(
                    "To use {}, you need to add your Cloudflare credentials. Follow these steps:",
                    match &self.target_agent {
                        ConfigurationViewTargetAgent::ZedAgent =>
                            "Zed's agent with Cloudflare Workers AI".into(),
                        ConfigurationViewTargetAgent::Other(agent) => agent.clone(),
                    }
                )))
                .child(
                    List::new()
                        .child(
                            ListBulletItem::new("")
                                .child(Label::new("Get your Account ID from"))
                                .child(ButtonLink::new(
                                    "Cloudflare dashboard",
                                    "https://dash.cloudflare.com",
                                )),
                        )
                        .child(
                            ListBulletItem::new("")
                                .child(Label::new(
                                    "Create an API token with Workers AI permissions at",
                                ))
                                .child(ButtonLink::new(
                                    "API Tokens page",
                                    "https://dash.cloudflare.com/profile/api-tokens",
                                )),
                        )
                        .child(ListBulletItem::new(
                            "Enter your Account ID and API token below",
                        )),
                )
                .child(
                    h_flex()
                        .mt_2()
                        .gap_2()
                        .child(Label::new("Account ID:").size(LabelSize::Small))
                        .child(self.account_id_editor.clone()),
                )
                .child(
                    h_flex()
                        .mt_2()
                        .gap_2()
                        .child(Label::new("API Token:").size(LabelSize::Small))
                        .child(self.api_key_editor.clone()),
                )
                .child(
                    Label::new(format!(
                        "You can also set the {} and {} environment variables and restart Zed.",
                        ACCOUNT_ID_ENV_VAR_NAME, API_KEY_ENV_VAR_NAME
                    ))
                    .size(LabelSize::Small)
                    .color(Color::Muted),
                )
                .into_any_element()
        } else {
            ConfiguredApiCard::new(configured_card_label)
                .disabled(env_var_set)
                .on_click(cx.listener(|this, _, window, cx| this.reset_credentials(window, cx)))
                .when(env_var_set, |this| {
                    this.tooltip_label(format!(
                        "To reset your credentials, unset the {} and {} environment variables.",
                        ACCOUNT_ID_ENV_VAR_NAME, API_KEY_ENV_VAR_NAME
                    ))
                })
                .into_any_element()
        }
    }
}
